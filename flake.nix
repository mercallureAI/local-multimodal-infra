{
  description = "local-multimodal-infra: development shells and the container root file systems (Linux x86_64)";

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

      # CUDA 13.0 + cuDNN 9: the runtime libraries of the ONNX Runtime 1.31
      # CUDA 13 build (built with CUDA 13.0).
      cuda = pkgs.cudaPackages_13_0;
      # cudart's libraries alone: its package also carries build inputs
      # (cccl, crt, patchelf hooks) that would land in the images.
      cudartLib = pkgs.runCommand "cuda-cudart-lib-${cuda.cuda_cudart.version}" { } ''
        mkdir -p $out/lib
        cp -a ${lib.getLib cuda.cuda_cudart}/lib/libcudart.so* $out/lib/
      '';
      cudaLibs = [ cudartLib ] ++ map lib.getLib [
        cuda.libcublas
        cuda.libcufft
        cuda.libcurand
        cuda.cudnn
      ];

      # nvcc 13.0 (with a gcc it supports) and the static CUDA runtime, for the
      # Unlimited-OCR custom op library (scripts/local/uocr_ops_build.py).
      cudaBuild = pkgs.symlinkJoin {
        name = "lmi-cuda-13.0-build";
        # cuda_crt: the crt/ headers, a package of their own since CUDA 13.
        paths = [ cuda.cuda_nvcc cuda.cuda_crt cuda.cuda_cudart cuda.cccl ];
      };

      # libstdc++ / zlib for the prebuilt ONNX Runtime libraries and the pip
      # wheels: binaries built here use Nix's loader, which ignores nix-ld.
      hostLibs = [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];

      # The official ONNX Runtime 1.31.0 builds from their NuGet packages
      # (GitHub no longer serves the release archives; the same pins as
      # scripts/local/fetch_onnxruntime.py), patched to load Nix's libraries.
      # The worker loads them at run time (ort `load-dynamic`).
      ortVersion = "1.31.0";
      ortNuget = { package, sha256, libs, cudaDeps ? false }: pkgs.stdenv.mkDerivation {
        pname = lib.toLower package;
        version = ortVersion;
        src = pkgs.fetchurl {
          url = "https://api.nuget.org/v3-flatcontainer/${lib.toLower package}/${ortVersion}/${lib.toLower package}.${ortVersion}.nupkg";
          inherit sha256;
        };
        nativeBuildInputs = [ pkgs.unzip pkgs.autoPatchelfHook ];
        buildInputs = [ pkgs.stdenv.cc.cc.lib ] ++ lib.optionals cudaDeps cudaLibs;
        # The driver's library comes from the host (or the NVIDIA container
        # runtime) at run time.
        autoPatchelfIgnoreMissingDeps = [ "libcuda.so.1" ];
        # cuDNN is loaded with dlopen: put it on the runpath too.
        appendRunpaths = lib.optionals cudaDeps [ "${lib.getLib cuda.cudnn}/lib" ];
        unpackPhase = "unzip -q $src 'runtimes/linux-x64/native/*'";
        installPhase = ''
          mkdir -p $out/lib
          for lib in ${lib.concatStringsSep " " libs}; do
            install -m755 runtimes/linux-x64/native/$lib $out/lib/
          done
          ln -s libonnxruntime.so $out/lib/libonnxruntime.so.1
        '';
      };
      ortCpu = ortNuget {
        package = "Microsoft.ML.OnnxRuntime";
        sha256 = "7e35fdb4f5adb62f01e60798e2e5ed05108f5fbbe1cca03fbcc37903cf7c5e3b";
        libs = [ "libonnxruntime.so" "libonnxruntime_providers_shared.so" ];
      };
      ortCuda = ortNuget {
        package = "Microsoft.ML.OnnxRuntime.Gpu.Linux";
        sha256 = "7cd256a2b6a0713a55bbb7f60b175ff004d462d56a07572a15a2ed07456514d7";
        libs = [ "libonnxruntime.so" "libonnxruntime_providers_shared.so" "libonnxruntime_providers_cuda.so" ];
        cudaDeps = true;
      };

      # The service binaries. ONNX Runtime is loaded at run time, so the
      # build needs no CUDA; `cuda` only turns the provider on.
      rustSrc = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [ ./Cargo.toml ./Cargo.lock ./crates ];
      };
      services = { cudaWorker }: pkgs.rustPlatform.buildRustPackage {
        pname = if cudaWorker then "lmi-worker-cuda" else "lmi-services";
        version = "0.1.0";
        src = rustSrc;
        cargoLock.lockFile = ./Cargo.lock;
        cargoBuildFlags = [ "-p" "local-cli" "--bin" "worker" ]
          ++ lib.optionals (!cudaWorker) [ "--bin" "controller" ];
        buildFeatures = lib.optionals cudaWorker [ "cuda" ];
        nativeBuildInputs = [ pkgs.pkg-config ];
        # nixpkgs has zstd-sys, onig_sys and libsqlite3-sys link the system
        # libraries.
        buildInputs = [ pkgs.zstd pkgs.oniguruma pkgs.sqlite ];
        doCheck = false;
      };
      servicesCpu = services { cudaWorker = false; };

      # The command-line client (crates/client/lmi): a workspace of its own
      # with its own lock file, so it vendors and builds only a few HTTP/JSON
      # crates. Other flakes (the shipyard sandbox image) take it as an
      # input with their nixpkgs following.
      lmi = pkgs.rustPlatform.buildRustPackage {
        pname = "lmi";
        version = "0.1.0";
        src = lib.fileset.toSource {
          root = ./crates/client/lmi;
          fileset = lib.fileset.unions [
            ./crates/client/lmi/Cargo.toml
            ./crates/client/lmi/Cargo.lock
            ./crates/client/lmi/src
          ];
        };
        cargoLock.lockFile = ./crates/client/lmi/Cargo.lock;
        meta.mainProgram = "lmi";
      };
      workerCuda = services { cudaWorker = true; };

      # The containers' root file systems: Dockerfile / Dockerfile.nvidia build
      # one of these in nixos/nix and copy it, with its Nix closure, into an
      # empty image, laid out as docker-compose*.yml expect: binaries in
      # /usr/local/bin, ONNX Runtime in /usr/local/lib (ORT_DYLIB_PATH), specs
      # in /app/configs, models mounted at /app/workdir.
      # (HTTPS clients use rustls with built-in roots: no CA bundle needed.)
      rootfs = { bins, ort }: pkgs.runCommand "lmi-rootfs" { } ''
        mkdir -p $out/app/workdir/models $out/usr/local/bin $out/usr/local/lib $out/etc
        cp -r ${./configs} $out/app/configs
        for bin in ${bins}/bin/*; do ln -s $bin $out/usr/local/bin/; done
        # All of them: ONNX Runtime looks for its providers beside itself.
        for lib in ${ort}/lib/*; do ln -s $lib $out/usr/local/lib/; done
        # What glibc looks up: users, and /etc/hosts before DNS.
        echo 'root:x:0:0:root:/root:/noshell' > $out/etc/passwd
        echo 'nobody:x:65534:65534:nobody:/:/noshell' >> $out/etc/passwd
        echo 'root:x:0:' > $out/etc/group
        echo 'nogroup:x:65534:' >> $out/etc/group
        echo 'hosts: files dns' > $out/etc/nsswitch.conf
      '';
      rootfsCpu = rootfs { bins = servicesCpu; ort = ortCpu; };
      # The NVIDIA container runtime mounts the driver's libraries
      # (libcuda.so.1) into /usr/lib/x86_64-linux-gnu (Debian-like hosts),
      # /usr/lib64 or /usr/lib (Arch), or, with CDI on a NixOS host, into
      # $NVIDIA_CTK_LIBCUDA_DIR or /run/opengl-driver/lib, and writes an
      # ld.so.cache that Nix's loader does not read: the worker starts
      # through a wrapper that puts them on LD_LIBRARY_PATH.
      # When the runtime's ldconfig left no libcuda.so.1 / libnvidia-ml.so.1
      # link (only libcuda.so.<driver version>), the wrapper makes them in
      # /tmp; when there is no libcuda at all, it says so (models would run on
      # the CPU).
      workerCudaWrapped = pkgs.writeShellScriptBin "worker" ''
        dirs=()
        for dir in "''${NVIDIA_CTK_LIBCUDA_DIR:-}" /run/opengl-driver/lib /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib; do
          if [ -n "$dir" ] && [ -d "$dir" ]; then dirs+=("$dir"); fi
        done
        libcuda=
        for dir in "''${dirs[@]}"; do
          for file in "$dir"/libcuda.so.1 "$dir"/libcuda.so.*[0-9]; do
            if [ -e "$file" ]; then libcuda=$file; break 2; fi
          done
        done
        if [ -z "$libcuda" ]; then
          echo "worker: no libcuda.so from the NVIDIA container runtime in ''${dirs[*]:-/run/opengl-driver/lib /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib}; CUDA models will run on the CPU" >&2
        else
          # libcuda.so.1 and libnvidia-ml.so.1 (NVML: GPU memory for the
          # runtime's eviction) by their sonames, beside the found libcuda.
          driver=''${libcuda%/*}
          link="/tmp/lmi-libcuda-$$"
          for soname in libcuda.so.1 libnvidia-ml.so.1; do
            if [ ! -e "$driver/$soname" ]; then
              for file in "$driver/''${soname%.1}".*[0-9]; do
                if [ -e "$file" ]; then
                  ${pkgs.coreutils}/bin/mkdir -p "$link"
                  ${pkgs.coreutils}/bin/ln -sf "$file" "$link/$soname"
                  break
                fi
              done
            fi
          done
          if [ -d "$link" ]; then dirs=("$link" "''${dirs[@]}"); fi
        fi
        path=$(IFS=:; echo "''${dirs[*]}")
        # No empty entry: that would search the working directory.
        export LD_LIBRARY_PATH="$path''${LD_LIBRARY_PATH:+''${path:+:}$LD_LIBRARY_PATH}"
        exec ${workerCuda}/bin/worker "$@"
      '';
      rootfsCuda = rootfs { bins = workerCudaWrapped; ort = ortCuda; };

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

      # The pinned ONNX Runtime from the store (ORT_DYLIB_PATH; test binaries
      # run from target/*/deps, so they need it too).
      ortHook = ''
        export LMI_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || echo "$PWD")"
        export LMI_ORT_CACHE="''${LMI_ORT_CACHE:-''${XDG_CACHE_HOME:-$HOME/.cache}/local-multimodal-infra/ort-cache}"
        export ORT_DYLIB_PATH="${ortCuda}/lib/libonnxruntime.so"
      '';
    in
    {
      packages.${system} = {
        onnxruntime-cpu = ortCpu;
        onnxruntime-cuda = ortCuda;
        # Docker layers of their own: the build tools (flake.nix alone) and
        # the vendored crates (Cargo.lock alone).
        build-tools = pkgs.symlinkJoin {
          name = "lmi-build-tools";
          paths = with pkgs; [ rustc cargo pkg-config zstd.dev oniguruma sqlite.dev stdenv.cc ];
        };
        cargo-deps = servicesCpu.cargoDeps;
        services = servicesCpu;
        worker-cuda = workerCuda;
        rootfs-cpu = rootfsCpu;
        rootfs-cuda = rootfsCuda;
        inherit lmi;
        default = servicesCpu;
      };

      devShells.${system} = {
        # Rust workspace, services, smoke harness and the Rust real-model
        # tests on CUDA 13 (`cargo build --release --bins --features cuda`).
        # It also has nvcc for scripts/local/uocr_ops_build.py.
        default = pkgs.mkShell {
          packages = common;
          shellHook = ''
            export LD_LIBRARY_PATH="/run/opengl-driver/lib:${lib.makeLibraryPath (hostLibs ++ cudaLibs)}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            export CUDA_HOME="${cudaBuild}"
            export NVCC="${cudaBuild}/bin/nvcc"
            export NVCC_CCBIN="${cuda.backendStdenv.cc}/bin/c++"
            ${ortHook}
            echo "[lmi] rust $(rustc --version | cut -d' ' -f2), ORT_DYLIB_PATH=$ORT_DYLIB_PATH"
          '';
        };

        # Python export / parity tools for Unlimited-OCR (and the other
        # PyTorch exporters that fit the same pins). torch and onnxruntime-gpu
        # are CUDA 13 wheels that bring their own CUDA libraries (cuDNN 9.15
        # there), so the libraries of the default shell are left out here.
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
