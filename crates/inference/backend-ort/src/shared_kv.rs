//! Fixed-capacity KV cache for decoder graphs whose attention reads `past_*`
//! and writes `present_*` in place (ORT `GroupQueryAttention` with a shared
//! past/present buffer, as exported by the onnxruntime-genai model builder).
//!
//! Each layer's cache is one `[batch, kv_heads, capacity, head_size]` tensor
//! allocated once on the session's device. The same memory is bound as the
//! `past` input (a borrowed view) and the `present` output (the owning
//! tensor), so decode steps never copy or reallocate the cache; the valid
//! length is carried by the `attention_mask` the caller binds for each run.
//!
//! The cache can be bound to several sessions of the same model (a prefill
//! and a decode graph): [`OrtSession::share_kv_binding`] binds another session
//! to the same device memory.
//!
//! [`OrtSession::create_zeroed_shared_kv_layers`] takes a shape per cache
//! tensor (each with the element type its graph input declares) and any
//! number of host outputs, for graphs that keep more than K/V per layer (a
//! router's keys) or return more than logits.

use super::*;
use crate::io_binding::owned_tensor;
use crate::shared_initializers::{device_view, element_size};
use half::f16;
use ort::{
    memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
    session::{IoBinding, SharedSessionInner},
    value::{DynTensorValueType, DynValue, Shape, Tensor},
};
use std::sync::Arc;

/// One cache layer: the graph input that reads it and the output that
/// writes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedKvPair {
    pub past_input: String,
    pub present_output: String,
}

/// One cache tensor with its own shape: `[batch, heads, capacity, dim]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedKvLayer {
    pub pair: SharedKvPair,
    pub shape: [usize; 4],
}

/// The cache tensors, shared by every binding made over them.
#[derive(Debug)]
pub(crate) struct KvStore {
    /// Owning device tensors, one per pair, with their shape and element.
    pub(crate) layers: Vec<(SharedKvPair, DynValue, [usize; 4], TensorElement)>,
    /// The first layer's shape and element (the uniform-cache accessors).
    shape: [usize; 4],
    element: TensorElement,
    pub(crate) device: (ProviderKind, Option<u32>),
    // Fields drop in declaration order: the tensors before their allocator.
    _allocator: Allocator,
}

// SAFETY: a `KvStore` is never mutated after construction. Bindings only read
// the tensors' device pointers and shapes through `&KvStore` (to create views),
// and the ORT allocator, tensors and memory info are released once, when the
// last `Arc` drops. Sharing it between threads therefore races on nothing.
unsafe impl Sync for KvStore {}
unsafe impl Send for KvStore {}

#[derive(Debug)]
pub struct SharedKvBinding {
    // Holds views into `store`, so it is released first.
    binding: IoBinding,
    session: Arc<SharedSessionInner>,
    host_outputs: Vec<String>,
    pub(crate) store: Arc<KvStore>,
    /// Last: held while the fields above are released (see `Drop`).
    drop_gate: crate::gpu_gate::DropGate,
}

impl SharedKvBinding {
    /// `[batch, kv_heads, capacity, head_size]` of every cache tensor.
    pub fn shape(&self) -> [usize; 4] {
        self.store.shape
    }

    /// The maximum number of tokens the cache holds.
    pub fn capacity(&self) -> usize {
        self.store.shape[2]
    }

    pub fn element(&self) -> TensorElement {
        self.store.element
    }

    /// Device bytes of all cache tensors.
    pub fn bytes(&self) -> usize {
        self.store
            .layers
            .iter()
            .map(|(_, _, shape, element)| {
                shape.iter().product::<usize>() * element_size(*element).unwrap_or(0)
            })
            .sum()
    }
}

impl OrtSession {
    /// Allocates the KV cache on the session's device and binds it in place.
    ///
    /// Every `past_input` must have shape `[batch, kv_heads, dynamic,
    /// head_size]` with the given batch/heads/head size, and all layers must
    /// share one element type (FP16 or FP32). `logits_output` is returned to
    /// host memory on every run.
    pub fn create_shared_kv_binding(
        &self,
        pairs: &[SharedKvPair],
        shape: [usize; 4],
        logits_output: &str,
    ) -> Result<SharedKvBinding> {
        self.shared_kv_binding(&uniform(pairs, shape)?, &[logits_output], false)
    }

    /// [`Self::create_shared_kv_binding`] with the cache zero-filled, for
    /// graphs that read every slot and mask the unused ones with an additive
    /// bias: masked slots must still hold finite values, as `0 * NaN` is NaN.
    pub fn create_zeroed_shared_kv_binding(
        &self,
        pairs: &[SharedKvPair],
        shape: [usize; 4],
        logits_output: &str,
    ) -> Result<SharedKvBinding> {
        self.shared_kv_binding(&uniform(pairs, shape)?, &[logits_output], true)
    }

    /// A zero-filled cache whose tensors each have their own shape (and the
    /// element type of their graph input), returning every `host_outputs`
    /// tensor on each run ([`Self::run_shared_kv_binding_outputs`]).
    pub fn create_zeroed_shared_kv_layers(
        &self,
        layers: &[SharedKvLayer],
        host_outputs: &[&str],
    ) -> Result<SharedKvBinding> {
        self.shared_kv_binding(layers, host_outputs, true)
    }

    fn shared_kv_binding(
        &self,
        layers: &[SharedKvLayer],
        host_outputs: &[&str],
        zeroed: bool,
    ) -> Result<SharedKvBinding> {
        if layers.is_empty() {
            return Err(InfraError::Backend(
                "shared KV binding needs at least one cache layer".to_string(),
            ));
        }
        if let Some(layer) = layers.iter().find(|layer| layer.shape.contains(&0)) {
            return Err(InfraError::Backend(format!(
                "shared KV cache shape {:?} has an empty dimension",
                layer.shape
            )));
        }
        let metadata = self.metadata();
        let elements = shared_kv_elements(metadata, layers)?;
        check_host_outputs(metadata, host_outputs)?;

        let device_memory = match (self.provider, self.device_id) {
            (ProviderKind::Cuda, Some(device_id)) if !self.whole_session_cpu_fallback_used() => {
                MemoryInfo::new(
                    AllocationDevice::CUDA,
                    device_id as i32,
                    AllocatorType::Device,
                    MemoryType::Default,
                )
                .map_err(map_ort_err)?
            }
            (ProviderKind::Cpu, _) => MemoryInfo::new(
                AllocationDevice::CPU,
                0,
                AllocatorType::Device,
                MemoryType::Default,
            )
            .map_err(map_ort_err)?,
            (provider, device_id) => {
                return Err(InfraError::Unsupported(format!(
                    "shared KV binding supports CPU and CUDA sessions; got {provider:?} on device {device_id:?} (whole-session CPU retry: {})",
                    self.whole_session_cpu_fallback_used()
                )))
            }
        };
        // Allocates (and zeroes) the cache on the device.
        let _gate = crate::gpu_shared();
        let allocator = Allocator::new(&self.real.session, device_memory).map_err(map_ort_err)?;
        let mut owners = Vec::with_capacity(layers.len());
        for (layer, element) in layers.iter().zip(&elements) {
            let dims = Shape::new(layer.shape.iter().map(|dim| *dim as i64));
            let owner = match element {
                TensorElement::F16 => cache_tensor::<f16>(&allocator, dims, zeroed)?,
                TensorElement::F32 => cache_tensor::<f32>(&allocator, dims, zeroed)?,
                other => {
                    return Err(InfraError::Backend(format!(
                        "shared KV cache element type {other:?} is not supported"
                    )))
                }
            };
            owners.push((layer.pair.clone(), owner, layer.shape, *element));
        }
        let store = Arc::new(KvStore {
            shape: layers[0].shape,
            element: elements[0],
            layers: owners,
            device: (self.provider, self.device_id),
            _allocator: allocator,
        });
        self.bind_kv_store(store, host_outputs)
    }

    /// Binds this session to the cache of `other` (made for another session
    /// of the same model on the same device): runs of either session read and
    /// update the same memory. Each binding must only run on its own session,
    /// and bindings of one cache must never run concurrently (they use
    /// different CUDA streams): keep them behind one owner that runs them in
    /// turn, as an adapter's `&mut self` does.
    pub fn share_kv_binding(
        &self,
        other: &SharedKvBinding,
        logits_output: &str,
    ) -> Result<SharedKvBinding> {
        self.share_kv_binding_outputs(other, &[logits_output])
    }

    /// [`Self::share_kv_binding`] returning every `host_outputs` tensor.
    pub fn share_kv_binding_outputs(
        &self,
        other: &SharedKvBinding,
        host_outputs: &[&str],
    ) -> Result<SharedKvBinding> {
        let store = Arc::clone(&other.store);
        if store.device != (self.provider, self.device_id) || self.whole_session_cpu_fallback_used()
        {
            return Err(InfraError::Backend(format!(
                "shared KV cache lives on {:?}; this session runs on {:?} {:?}",
                store.device, self.provider, self.device_id
            )));
        }
        let layers = store
            .layers
            .iter()
            .map(|(pair, _, shape, _)| SharedKvLayer {
                pair: pair.clone(),
                shape: *shape,
            })
            .collect::<Vec<_>>();
        let elements = shared_kv_elements(self.metadata(), &layers)?;
        for ((pair, _, _, element), expected) in store.layers.iter().zip(elements) {
            if *element != expected {
                return Err(InfraError::Backend(format!(
                    "shared KV cache `{}` is {element:?}; this session expects {expected:?}",
                    pair.past_input
                )));
            }
        }
        self.bind_kv_store(store, host_outputs)
    }

    fn bind_kv_store(&self, store: Arc<KvStore>, host_outputs: &[&str]) -> Result<SharedKvBinding> {
        check_host_outputs(self.metadata(), host_outputs)?;
        let mut binding = self.real.session.create_binding().map_err(map_ort_err)?;
        for (pair, owner, shape, element) in &store.layers {
            let bytes = shape.iter().product::<usize>()
                * element_size(*element).expect("cache element is F16 or F32");
            // Views borrow the store's memory; the binding holds them and is
            // dropped before the store.
            let past = device_view(owner, shape, bytes, &pair.past_input)?;
            binding
                .bind_input(pair.past_input.as_str(), &past)
                .map_err(map_ort_err)?;
            let present = device_view(owner, shape, bytes, &pair.present_output)?;
            binding
                .bind_output(pair.present_output.as_str(), present)
                .map_err(map_ort_err)?;
        }
        for output in host_outputs {
            binding
                .bind_output_to_device(*output, &host_output_memory()?)
                .map_err(map_ort_err)?;
        }
        Ok(SharedKvBinding {
            drop_gate: Default::default(),
            binding,
            session: self.real.session.inner(),
            host_outputs: host_outputs.iter().map(|name| name.to_string()).collect(),
            store,
        })
    }

    /// Runs one step: `host_inputs` (token ids, attention mask, ...) are
    /// copied in, the cache is updated in place, and the logits come back.
    pub fn run_shared_kv_binding(
        &mut self,
        binding: &mut SharedKvBinding,
        host_inputs: Vec<OrtTensorInput>,
    ) -> Result<OrtTensorOutput> {
        first_output(self.run_kv_binding(binding, host_inputs, None)?)
    }

    /// One step returning every host output of the binding, in its order.
    pub fn run_shared_kv_binding_outputs(
        &mut self,
        binding: &mut SharedKvBinding,
        host_inputs: Vec<OrtTensorInput>,
    ) -> Result<Vec<OrtTensorOutput>> {
        self.run_kv_binding(binding, host_inputs, None)
    }

    /// [`Self::run_shared_kv_binding_outputs`], then shrinks this session's
    /// device arena (see [`Self::run_shared_kv_binding_releasing_memory`]).
    pub fn run_shared_kv_binding_outputs_releasing_memory(
        &mut self,
        binding: &mut SharedKvBinding,
        host_inputs: Vec<OrtTensorInput>,
    ) -> Result<Vec<OrtTensorOutput>> {
        let shrink = self.arena_name();
        self.run_kv_binding(binding, host_inputs, shrink.as_deref())
    }

    fn arena_name(&self) -> Option<String> {
        match (self.provider, self.device_id) {
            (ProviderKind::Cuda, Some(device)) if !self.whole_session_cpu_fallback_used() => {
                Some(format!("gpu:{device}"))
            }
            _ => None,
        }
    }

    /// [`Self::run_shared_kv_binding`], then shrinks this session's device
    /// arena so the run's activations go back to the driver (effective with
    /// [`CudaMemoryOptions::arena_same_as_requested`]): for a long prefill
    /// whose activations the following decode steps do not need.
    pub fn run_shared_kv_binding_releasing_memory(
        &mut self,
        binding: &mut SharedKvBinding,
        host_inputs: Vec<OrtTensorInput>,
    ) -> Result<OrtTensorOutput> {
        let shrink = self.arena_name();
        first_output(self.run_kv_binding(binding, host_inputs, shrink.as_deref())?)
    }

    fn run_kv_binding(
        &mut self,
        binding: &mut SharedKvBinding,
        host_inputs: Vec<OrtTensorInput>,
        shrink_arenas: Option<&str>,
    ) -> Result<Vec<OrtTensorOutput>> {
        if !Arc::ptr_eq(&binding.session, &self.real.session.inner()) {
            return Err(InfraError::Backend(
                "shared KV binding was used with a different session".to_string(),
            ));
        }
        // The cache inputs are bound already: check only that these exist.
        for input in &host_inputs {
            if !self
                .metadata()
                .inputs
                .iter()
                .any(|meta| meta.name == input.name)
            {
                return Err(InfraError::Backend(format!(
                    "shared KV run input `{}` is not a graph input",
                    input.name
                )));
            }
        }
        // Binding a host input copies it to the device now (and clearing frees
        // the copies): under the gate, like the run.
        let _gate = crate::gpu_shared();
        for input in host_inputs {
            let name = input.name.clone();
            let value = owned_tensor(input)?;
            // Re-binding a name replaces the previous value; the cache views
            // bound at creation stay in place.
            binding
                .binding
                .bind_input(name, &value)
                .map_err(map_ort_err)?;
        }
        // Host outputs may change shape with the inputs (logits of every
        // position, a batch); rebind so ORT allocates anew.
        for output in &binding.host_outputs {
            binding
                .binding
                .bind_output_to_device(output, &host_output_memory()?)
                .map_err(map_ort_err)?;
        }
        let outputs = match shrink_arenas {
            None => self
                .real
                .session
                .run_binding(&binding.binding)
                .map_err(map_ort_err)?,
            Some(arenas) => {
                let mut options = ort::session::RunOptions::new().map_err(map_ort_err)?;
                options
                    .set("memory.enable_memory_arena_shrinkage", arenas)
                    .map_err(map_ort_err)?;
                self.real
                    .session
                    .run_binding_with_options(&binding.binding, &options)
                    .map_err(map_ort_err)?
            }
        };
        let mut found = binding
            .host_outputs
            .iter()
            .map(|_| None)
            .collect::<Vec<Option<OrtTensorOutput>>>();
        for (name, value) in outputs {
            if let Some(index) = binding.host_outputs.iter().position(|o| o == name) {
                found[index] = Some(extract_host_output(name, value)?);
            }
        }
        found
            .into_iter()
            .zip(&binding.host_outputs)
            .map(|(output, name)| {
                output.ok_or_else(|| {
                    InfraError::Backend(format!("shared KV run returned no `{name}` output"))
                })
            })
            .collect()
    }
}

fn first_output(outputs: Vec<OrtTensorOutput>) -> Result<OrtTensorOutput> {
    outputs
        .into_iter()
        .next()
        .ok_or_else(|| InfraError::Backend("shared KV run returned no output".to_string()))
}

/// The same shape for every pair (the uniform-cache API).
fn uniform(pairs: &[SharedKvPair], shape: [usize; 4]) -> Result<Vec<SharedKvLayer>> {
    Ok(pairs
        .iter()
        .map(|pair| SharedKvLayer {
            pair: pair.clone(),
            shape,
        })
        .collect())
}

fn check_host_outputs(metadata: &SessionMetadata, host_outputs: &[&str]) -> Result<()> {
    if host_outputs.is_empty() {
        return Err(InfraError::Backend(
            "shared KV binding needs at least one host output".to_string(),
        ));
    }
    for name in host_outputs {
        if !metadata.outputs.iter().any(|output| output.name == *name) {
            return Err(InfraError::Backend(format!(
                "shared KV binding host output `{name}` is not a graph output"
            )));
        }
    }
    Ok(())
}

fn host_output_memory() -> Result<MemoryInfo<'static>> {
    MemoryInfo::new(
        AllocationDevice::CPU,
        0,
        AllocatorType::Device,
        MemoryType::CPUOutput,
    )
    .map_err(map_ort_err)
}

fn cache_tensor<T>(allocator: &Allocator, dims: Shape, zeroed: bool) -> Result<DynValue>
where
    T: ort::value::PrimitiveTensorElementType + std::fmt::Debug + Default + Clone + 'static,
{
    let mut owner = Tensor::<T>::new(allocator, dims.clone()).map_err(map_ort_err)?;
    if zeroed {
        let len = dims.iter().product::<i64>() as usize;
        let zeros =
            Tensor::<T>::from_array((dims, vec![T::default(); len])).map_err(map_ort_err)?;
        zeros.copy_into(&mut owner).map_err(map_ort_err)?;
    }
    Ok(owner.into_dyn())
}

/// The element type of each layer's graph input (checked against its shape).
fn shared_kv_elements(
    metadata: &SessionMetadata,
    layers: &[SharedKvLayer],
) -> Result<Vec<TensorElement>> {
    let mut elements = Vec::with_capacity(layers.len());
    for layer in layers {
        let pair = &layer.pair;
        let shape = layer.shape;
        let input = metadata
            .inputs
            .iter()
            .find(|input| input.name == pair.past_input)
            .ok_or_else(|| {
                InfraError::Backend(format!(
                    "shared KV input `{}` is not a graph input",
                    pair.past_input
                ))
            })?;
        if !metadata
            .outputs
            .iter()
            .any(|output| output.name == pair.present_output)
        {
            return Err(InfraError::Backend(format!(
                "shared KV output `{}` is not a graph output",
                pair.present_output
            )));
        }
        if input.shape.len() != 4 {
            return Err(InfraError::Backend(format!(
                "shared KV input `{}` has rank {}, expected 4",
                input.name,
                input.shape.len()
            )));
        }
        for axis in [1usize, 3] {
            let dim = input.shape[axis];
            if dim > 0 && dim as usize != shape[axis] {
                return Err(InfraError::Backend(format!(
                    "shared KV input `{}` axis {axis} is {dim}, expected {}",
                    input.name, shape[axis]
                )));
            }
        }
        elements.push(input.element_type);
    }
    Ok(elements)
}

fn extract_host_output(name: &str, value: DynValue) -> Result<OrtTensorOutput> {
    let value = value
        .downcast::<DynTensorValueType>()
        .map_err(map_ort_err)?;
    if !value.memory_info().is_cpu_accessible() {
        return Err(InfraError::Backend(format!(
            "host output `{name}` is not CPU accessible"
        )));
    }
    if let Ok((shape, data)) = value.try_extract_tensor::<f32>() {
        return Ok(OrtTensorOutput {
            name: name.to_string(),
            shape: shape_to_usize(name, shape)?,
            data: OrtTensorData::F32(data.to_vec()),
        });
    }
    if let Ok((shape, data)) = value.try_extract_tensor::<f16>() {
        return Ok(OrtTensorOutput {
            name: name.to_string(),
            shape: shape_to_usize(name, shape)?,
            data: OrtTensorData::F16(data.to_vec()),
        });
    }
    if let Ok((shape, data)) = value.try_extract_tensor::<i64>() {
        return Ok(OrtTensorOutput {
            name: name.to_string(),
            shape: shape_to_usize(name, shape)?,
            data: OrtTensorData::I64(data.to_vec()),
        });
    }
    Err(InfraError::Backend(format!(
        "host output `{name}` is not FP32, FP16 or INT64"
    )))
}

impl Drop for SharedKvBinding {
    fn drop(&mut self) {
        // Its device buffers (and possibly the session) are freed as the
        // fields drop: not while a CUDA graph is being captured.
        self.drop_gate.hold();
    }
}
