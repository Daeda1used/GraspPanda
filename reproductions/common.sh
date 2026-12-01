# Shared functions of the reproduction scripts (reproductions/<family>/<method>/run.sh).
#
# Usage in a script:
#   source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
#   repro_init <method-id> "$@"       # sets HERE, WORK, DATA_ROOT and STAGE
#   STAGES=(code env weights eval)    # optional: the stages of the script
#   NEEDS=("<path>|<hint>")           # optional: paths that `check` reports as found or missing
#   NEED_GRASPPANDA=1                 # optional: `check` reports whether Python imports grasppanda
#   repro_common_stages               # runs `help` and `check`, validates STAGE, creates WORK
#
# Environment (all optional):
#   GRASPPANDA_DATA       dataset root, one folder per dataset       default: <repository>/data
#   GRASPPANDA_REPRO      root for clones, weights and outputs       default: <repository>/work_dirs/reproductions
#   REPRO_ENV_PREFIX      name prefix of the conda environments      default: repro-
#   REPRO_CONDA_ENVS      folder of the conda environments           default: $(conda info --base)/envs
#   CUDA_VISIBLE_DEVICES  GPU index                                  default: 0
#   CUDA_HOME             CUDA toolkit for compiled extensions       default: set by each script
# Relative paths in GRASPPANDA_DATA, GRASPPANDA_REPRO and REPRO_CONDA_ENVS are resolved against
# the working directory. With REPRO_CONDA_ENVS set, conda creates and resolves named
# environments in that folder.
#
# Stages common to all scripts:
#   help    Prints the header comment of the script. Exit status 0. Default without a stage.
#   check   Prints the resolved paths and each required tool and path as found or missing.
#           Writes nothing. Exit status 0 if nothing is missing, 1 otherwise.
#   all     Runs every stage of the script in order.
# With STAGES set, a stage that is not `help`, `check`, `all` or a member of STAGES exits with
# status 2 and a one-line message.

REPRO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(dirname "$REPRO_ROOT")

# Absolute form of <path>. A relative path is resolved against the working directory.
repro_abspath() {
  case "$1" in
    /*) echo "$1" ;;
    *) echo "$PWD/${1#./}" ;;
  esac
}

# repro_init <method-id> [stage [arguments]]: resolve the paths of a method and the stage.
# HERE is the method folder in the repository, WORK its folder under GRASPPANDA_REPRO.
# Paths given in the environment are exported in absolute form for child processes.
repro_init() {
  REPRO_ID=$1
  shift
  HERE=$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)
  REPRO_SCRIPT=$HERE/$(basename "${BASH_SOURCE[1]}")
  DATA_ROOT=$(repro_abspath "${GRASPPANDA_DATA:-$REPO_ROOT/data}")
  WORK=$(repro_abspath "${GRASPPANDA_REPRO:-$REPO_ROOT/work_dirs/reproductions}")/$REPRO_ID
  [ -z "${GRASPPANDA_DATA:-}" ] || export GRASPPANDA_DATA=$DATA_ROOT
  [ -z "${GRASPPANDA_REPRO:-}" ] || export GRASPPANDA_REPRO=${WORK%/*}
  if [ -n "${REPRO_CONDA_ENVS:-}" ]; then
    REPRO_CONDA_ENVS=$(repro_abspath "$REPRO_CONDA_ENVS")
    # conda creates and resolves named environments in the same folder
    export REPRO_CONDA_ENVS CONDA_ENVS_DIRS=$REPRO_CONDA_ENVS
  fi
  STAGE=${1:-help}
  export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
  STAGES=()
  NEEDS=()
}

# Name of a conda environment: repro_env <stack>  ->  repro-<stack>
repro_env() {
  echo "${REPRO_ENV_PREFIX:-repro-}$1"
}

# Path of a conda environment: repro_env_prefix <stack>  ->  <REPRO_CONDA_ENVS>/repro-<stack>
repro_env_prefix() {
  echo "${REPRO_CONDA_ENVS:-$(conda info --base 2>/dev/null)/envs}/$(repro_env "$1")"
}

# True if the requested stage is <name> or `all`: if repro_stage weights; then ...; fi
repro_stage() {
  [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]
}

# repro_fetch <url> <file> <sha256>: download <file> if it is absent, then verify its SHA-256.
repro_fetch() {
  local url=$1 file=$2 sha=$3
  mkdir -p "$(dirname "$file")"
  [ -s "$file" ] || {
    curl -fL --retry 3 -C - -o "$file.part" "$url"
    mv "$file.part" "$file"
  }
  repro_sha256 "$file" "$sha"
}

# repro_sha256 <file> <sha256>: exit with status 1 if the SHA-256 of <file> differs.
repro_sha256() {
  echo "$2  $1" | sha256sum -c --quiet - || {
    echo "SHA-256 mismatch: $1 (expected $2). Delete the file and run the stage again." >&2
    exit 1
  }
}

# Print the header comment of the script.
repro_help() {
  awk 'NR == 1 && /^#!/ {next} /^#/ {sub(/^# ?/, ""); print; next} {exit}' "$REPRO_SCRIPT"
}

# Print the resolved paths and each required tool and path as found or missing.
# Writes nothing. Returns 1 if anything is missing.
repro_check() {
  local missing=0 cmd need path hint
  echo "method     $REPRO_ID"
  echo "script     $REPRO_SCRIPT"
  echo "data       $DATA_ROOT   (GRASPPANDA_DATA)"
  echo "work       $WORK   (GRASPPANDA_REPRO)"
  if [ -n "${REPRO_CONDA_ENVS:-}" ] || command -v conda >/dev/null 2>&1; then
    echo "envs       $(repro_env_prefix '*')   (REPRO_CONDA_ENVS, REPRO_ENV_PREFIX)"
  else
    echo "envs       $(repro_env '*')   (REPRO_ENV_PREFIX)"
  fi
  echo "GPU        CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  for cmd in git curl conda nvidia-smi; do
    if command -v "$cmd" >/dev/null 2>&1; then
      echo "found      $cmd"
    else
      echo "missing    $cmd"
      missing=$((missing + 1))
    fi
  done
  if [ "${NEED_GRASPPANDA:-0}" = 1 ]; then
    if (cd "$REPO_ROOT" && python -c "import grasppanda") 2>/dev/null; then
      echo "found      grasppanda ($(command -v python))"
    else
      echo "missing    grasppanda in the active Python environment   (pip install -e . in $REPO_ROOT)"
      missing=$((missing + 1))
    fi
  fi
  for need in "${NEEDS[@]}"; do
    path=${need%%|*}
    hint=${need#*|}
    if [ -e "$path" ]; then
      echo "found      $path"
    else
      echo "missing    $path   ($hint)"
      missing=$((missing + 1))
    fi
  done
  if [ "$missing" -eq 0 ]; then
    echo "ready"
  else
    echo "not ready ($missing missing)"
    return 1
  fi
}

# Run `help` or `check` and exit. With STAGES set, exit with status 2 if STAGE is not `all`
# or a member of STAGES. Otherwise create WORK and return to the script.
repro_common_stages() {
  local known
  case "$STAGE" in
    help | -h | --help)
      repro_help
      exit 0
      ;;
    check)
      repro_check && exit 0
      exit 1
      ;;
  esac
  if [ "$STAGE" != all ] && [ "${#STAGES[@]}" -gt 0 ]; then
    for known in "${STAGES[@]}"; do
      [ "$known" != "$STAGE" ] || break
    done
    if [ "$known" != "$STAGE" ]; then
      echo "unknown stage '$STAGE' (stages: ${STAGES[*]} all)" >&2
      exit 2
    fi
  fi
  mkdir -p "$WORK"
}
