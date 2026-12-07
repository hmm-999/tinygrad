{
  description = "tinygrad env";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        python = pkgs.python3.withPackages (ps: with ps; [
          jinja2
          mypy
          numpy
          pytest
          pytest-xdist
          ruff
        ]);
        # Build tools only: XDNA execution talks directly to amdxdna from Python.
        peano = pkgs.stdenvNoCC.mkDerivation {
          pname = "peano";
          version = "22.0.0.2026120601";
          src = pkgs.fetchurl {
            url = "https://github.com/Xilinx/llvm-aie/releases/download/nightly/llvm_aie-22.0.0.2026120601%2B1ebbbcbd-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
            sha256 = "cabdd81bdbd37870acc9f6845be2db31c96d3fb872f5496276874223b4f976e4";
          };
          nativeBuildInputs = [ pkgs.unzip pkgs.autoPatchelfHook ];
          buildInputs = [ pkgs.stdenv.cc.cc.lib pkgs.zlib pkgs.ncurses pkgs.libxml2 ];
          unpackPhase = "unzip -q $src";
          installPhase = ''
            mkdir -p "$out"
            cp -r llvm-aie/. "$out/"
          '';
          dontStrip = true;
        };
        mlir-aie = pkgs.stdenvNoCC.mkDerivation {
          pname = "mlir-aie-tools";
          version = "1.4.5";
          src = pkgs.fetchurl {
            url = "https://github.com/Xilinx/mlir-aie/releases/download/v1.4.5/mlir_aie-1.4.5-cp312-cp312-manylinux_2_35_x86_64.whl";
            sha256 = "db95882eac71a3990d51bae15fa11e07eb8bf8548ed3438ec30975f4c1a2392b";
          };
          nativeBuildInputs = [ pkgs.unzip pkgs.autoPatchelfHook ];
          buildInputs = [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];
          unpackPhase = "unzip -q $src";
          installPhase = ''
            mkdir -p "$out"
            cp -r mlir_aie/{bin,lib,include,runtime_lib,aie_runtime_lib} "$out/"
            cp mlir_aie.libs/* "$out/lib/"
            # These entry points require Python bindings; the native compiler does not.
            rm "$out/bin/aie-hsaco" "$out/bin/aie-hsaco-dump" "$out/bin/txn2mlir.py"
          '';
          dontStrip = true;
        };
        # Official HRX build uses the host's amdxdna driver directly, without XRT.
        fastflowlm = pkgs.stdenvNoCC.mkDerivation rec {
          pname = "fastflowlm-hrx";
          version = "1.0.14";
          src = pkgs.fetchurl {
            url = "https://github.com/ROCm/FastFlowLM/releases/download/v${version}/HRX_fastflowlm_${version}_linux.tar.gz";
            hash = "sha256-FE+zbBIouyfnO1434oS1BYLjBt87EWZrUehN3DUGu9c=";
          };
          sourceRoot = ".";
          nativeBuildInputs = [ pkgs.autoPatchelfHook pkgs.makeWrapper ];
          buildInputs = [ pkgs.stdenv.cc.cc.lib pkgs.curl ];
          dontConfigure = true;
          dontBuild = true;
          installPhase = ''
            runHook preInstall
            mkdir -p "$out/libexec/fastflowlm" "$out/bin"
            cp -r flm-real lib xclbins model_list.json model_info.json \
              LICENSE_RUNTIME.txt LICENSE_BINARY.txt THIRD_PARTY_NOTICES.txt \
              "$out/libexec/fastflowlm/"
            makeWrapper "$out/libexec/fastflowlm/flm-real" "$out/bin/flm"
            runHook postInstall
          '';
          meta = {
            description = "FastFlowLM with the HRX runtime for AMD XDNA 2 NPUs";
            platforms = [ "x86_64-linux" ];
            mainProgram = "flm";
          };
        };
      in
      {
        packages = pkgs.lib.optionalAttrs (system == "x86_64-linux") {
          inherit fastflowlm;
          inherit peano mlir-aie;
        };
        devShells.default = pkgs.mkShell ({
          packages = with pkgs; [
            git
            ripgrep
            uv
            python
            clang
          ] ++ pkgs.lib.optionals (system == "x86_64-linux") [ fastflowlm mlir-aie ];

          shellHook = ''
            # Override stdenv's CC after setup; tinygrad needs freestanding kernels without wrapper flags.
            export CC=${pkgs.llvmPackages.clang-unwrapped}/bin/clang
            echo "Entered dev shell"
          '';
        } // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
          # tinygrad's ctypes loader needs explicit paths to Nix's system libraries.
          LIBC_PATH = "${pkgs.lib.getLib pkgs.stdenv.cc.libc}/lib/libc.so.6";
          M_PATH = "${pkgs.lib.getLib pkgs.stdenv.cc.libc}/lib/libm.so.6";
          LLVM_PATH = "${pkgs.lib.getLib pkgs.llvmPackages.llvm}/lib/libLLVM.so";
          XDNA_UAPI_INCLUDE = "${pkgs.linuxHeaders}/include";
        } // pkgs.lib.optionalAttrs (system == "x86_64-linux") {
          XDNA_PEANO = "${peano}";
          XDNA_AIECC = "${mlir-aie}/bin/aiecc";
        });
      });
}
