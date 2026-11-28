{
  description = "local-multimodal-infra development shells (NixOS / Linux x86_64)";

  # Same nixpkgs commit as the workstation's NixOS config, so everything comes
  # from the local store or the binary cache.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        # CUDA and cuDNN are unfree.
        config.allowUnfree = true;
      };
      lib = pkgs.lib;

      # Runtime libraries of the pinned ONNX Runtime 1.31 CUDA 12 build
      # (scripts/local/fetch_onnxruntime.py): CUDA 12.8 + cuDNN 9.27, the same
      # versions as Dockerfile.nvidia.
      cuda = pkgs.cudaPackages_12_8;
      cudaLibs = map lib.getLib [
        cuda.cuda_cudart
        cuda.libcublas
        cuda.libcufft
        cuda.libcurand
        cuda.cudnn
      ];

      # nvcc 12.8 (with a gcc it supports) and the static CUDA runtime, for the
      # Unlimited-OCR custom op library (scripts/local/uocr_ops_build.py).
      cudaBuild = pkgs.symlinkJoin {
        name = "lmi-cuda-12.8-build";
        paths = [ cuda.cuda_nvcc cuda.cuda_cudart cuda.cccl ];
      };

      # libstdc++ / zlib for the prebuilt ONNX Runtime libraries and the pip
      # wheels: binaries built here use Nix's loader, which ignores nix-ld.
      hostLibs = [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];

      common = with pkgs; [
        rustc
        cargo
        clippy
        rustfmt
        rust-analyzer
        pkg-config
        python311
        uv
        git
        curl
      ];

      # Puts the pinned ONNX Runtime beside target/{release,debug} once and
      # points ORT_DYLIB_PATH at it (test binaries run from target/*/deps).
      # The download cache is shared by all worktrees; when GitHub cannot
      # serve the archive, an extracted copy in
      # $LMI_ORT_CACHE/onnxruntime-linux-x64-gpu_cuda12-1.31.0/ is used
      # (checked file by file, see fetch_onnxruntime.py).
      ortHook = ''
        export LMI_ROOT="$PWD"
        export LMI_ORT_CACHE="''${LMI_ORT_CACHE:-''${XDG_CACHE_HOME:-$HOME/.cache}/local-multimodal-infra/ort-cache}"
        if [ ! -e "$LMI_ROOT/target/release/libonnxruntime.so" ] || [ ! -e "$LMI_ROOT/target/debug/libonnxruntime.so" ]; then
          echo "[lmi] fetching the pinned ONNX Runtime into target/{release,debug}"
          python3 -m scripts.local.fetch_onnxruntime --cache "$LMI_ORT_CACHE" || echo "[lmi] fetch_onnxruntime failed; rerun it by hand"
        fi
        export ORT_DYLIB_PATH="$LMI_ROOT/target/release/libonnxruntime.so"
      '';
    in
    {
      devShells.${system} = {
        # Rust workspace, services, smoke harness and the Rust real-model
        # tests on CUDA 12 (`cargo build --release --bins --features cuda`).
        default = pkgs.mkShell {
          packages = common;
          shellHook = ''
            export LD_LIBRARY_PATH="/run/opengl-driver/lib:${lib.makeLibraryPath (hostLibs ++ cudaLibs)}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            ${ortHook}
            echo "[lmi] rust $(rustc --version | cut -d' ' -f2), ORT_DYLIB_PATH=$ORT_DYLIB_PATH"
          '';
        };

        # Python export / parity tools for Unlimited-OCR (and the other
        # PyTorch exporters that fit the same pins). torch and onnxruntime-gpu
        # are CUDA 13 wheels that bring their own CUDA libraries, so the
        # CUDA 12 libraries of the default shell are left out here.
        ocr-export = pkgs.mkShell {
          packages = common;
          shellHook = ''
            export LD_LIBRARY_PATH="/run/opengl-driver/lib:${lib.makeLibraryPath hostLibs}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            export CUDA_HOME="${cudaBuild}"
            export NVCC="${cudaBuild}/bin/nvcc"
            export NVCC_CCBIN="${cuda.backendStdenv.cc}/bin/c++"
            # Triton (upstream's sparse attention kernels) looks for libcuda
            # through /sbin/ldconfig, which NixOS does not have.
            export TRITON_LIBCUDA_PATH=/run/opengl-driver/lib
            ${ortHook}
            req="$LMI_ROOT/scripts/local/requirements/unlimited-ocr-export.txt"
            venv="$LMI_ROOT/.venv-ocr-export"
            stamp="$venv/.requirements.sha256"
            want="$(sha256sum "$req" | cut -d' ' -f1)"
            if [ ! -x "$venv/bin/python" ]; then
              uv venv --python "${pkgs.python311}/bin/python3.11" "$venv"
            fi
            if [ "$(cat "$stamp" 2>/dev/null)" != "$want" ]; then
              echo "[lmi] installing $req into $venv"
              uv pip install --python "$venv/bin/python" -r "$req" && echo "$want" > "$stamp"
            fi
            export VIRTUAL_ENV="$venv"
            export PATH="$venv/bin:$PATH"
            # The CUDA 13 libraries of the pip wheels (cublas, cudnn, ...):
            # torch preloads them itself, onnxruntime-gpu needs them on the path.
            for dir in "$venv"/lib/python3.11/site-packages/nvidia/*/lib; do
              [ -d "$dir" ] && export LD_LIBRARY_PATH="$dir:$LD_LIBRARY_PATH"
            done
            echo "[lmi] export venv $venv ($(python --version))"
          '';
        };
      };
    };
}
