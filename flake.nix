{
  description = "Unified multi-object tracking.";

  inputs = {
    tue-p8n.url = "github:tue-p8n/nix";
    nixpkgs.follows = "tue-p8n/nixpkgs";
    treefmt.follows = "tue-p8n/treefmt";
    flake-parts.url = "github:hercules-ci/flake-parts";
    git-hooks = {
      url = "github:cachix/git-hooks.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = inputs @ {flake-parts, ...}:
    flake-parts.lib.mkFlake {inherit inputs;} {
      imports = [
        inputs.treefmt.flakeModule
        inputs.git-hooks.flakeModule
        inputs.tue-p8n.flakeModules.cuda
      ];
      systems = [
        "x86_64-linux"
      ];
      perSystem = {
        config,
        pkgs,
        p8n,
        ...
      }: let
        pyproject = p8n.uv.readProject ./.;
      in {
        # Formatter.
        treefmt = {
          programs = {
            # Nix
            alejandra.enable = true;
            deadnix.enable = true;

            # Shell
            shellcheck.enable = true;
            shfmt.enable = true;

            # C/C++, CUDA
            clang-format.enable = true;
            clang-tidy.enable = true;

            # Python
            ruff.check = true;
            ruff.format = true;

            # Yaml
            yamlfmt.enable = true;

            # TOML
            taplo.enable = true;
          };
          settings = {
            global.excludes = [
              "docs/5.notebooks/**"
            ];

            formatter = {
              ruff-check.priority = 1;
              ruff-check.options = ["--fix-only"];
              ruff-format.priority = 2;
            };
          };
        };

        # Git Hooks.
        # https://github.com/cachix/git-hooks.nix/blob/master/flake-module.nix
        pre-commit.settings = {
          package = pkgs.prek;
          hooks = {
            # Treefmt (see above)
            treefmt = {
              enable = true;
              package = config.treefmt.build.wrapper;
            };

            # File hygiene.
            check-toml.enable = true;
            check-yaml.enable = true;
            check-json.enable = true;
            check-merge-conflicts.enable = true;
            check-added-large-files.enable = true;
            end-of-file-fixer.enable = true;
            trim-trailing-whitespace = {
              enable = true;

              # Preserve markdown "two trailing spaces = line break" semantics.
              args = ["--markdown-linebreak-ext=md"];
            };
          };
        };

        # Packages.
        packages.default = pyproject.mkVenv {
          accelerator = "cuda13_0";
        };

        # Shells for `nix develop.`
        # Provides a CUDA environment.
        devShells.default = pyproject.mkShell {
          accelerator = "cuda13_0";
        };
      };
      flake = {};
    };
}
