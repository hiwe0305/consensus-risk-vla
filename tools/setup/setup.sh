#!/usr/bin/env bash
# Set up the upstream code, virtualenvs, checkpoints and assets needed to run new episodes, inside this repository.
#
#   bash tools/setup/setup.sh COMPONENT...    COMPONENT: vlabench, libero, liberopro, robocasa, groot or all
#   bash tools/setup/setup.sh check           report what is installed; changes nothing
#   DRY_RUN=1 bash tools/setup/setup.sh all   print every command instead of running it
#
# The steps reproduce the environments that produced the article's runs: the same pinned commits, package pins,
# --exclude-newer dates and checkpoint revisions.
# Everything is written under the repository, and all of it is git-ignored:
#   external/      upstream code at pinned commits     .venv-<name>/   one virtualenv per environment
#   checkpoints/   policy checkpoints and tokenizer    data/assets/    simulator asset archives
#   .libero/, .libero-pro/   LIBERO configuration       .cache/         uv, Python and Hugging Face caches
# Re-running is safe: finished steps are skipped (marker files .complete). Nothing outside the repository is written.
# Needs git, curl, unzip and python3 (>= 3.10, only to install uv). Running episodes needs an NVIDIA GPU with EGL.
# Disk: about 95 GB for all components (checkpoints 78 GB, assets 17 GB) plus the virtualenvs.
set -uo pipefail

R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
E=$R/external
CK=$R/checkpoints
AS=$R/data/assets
DRY=${DRY_RUN:-}

log() { echo "$(date '+%F %T') $*"; }
fail() {
  log "SETUP FAILED: $*"
  exit 1
}
# x CMD...: run a command, or print it under DRY_RUN
x() {
  if [[ -n $DRY ]]; then
    printf '+ %s\n' "$*"
  else
    "$@"
  fi
}
# pyrun PYTHON NAME ARGS... <<'PY' ... PY: run an inline Python script, or name it under DRY_RUN
pyrun() {
  local py=$1 name=$2
  shift 2
  if [[ -n $DRY ]]; then
    cat > /dev/null
    printf '+ %s <inline: %s> %s\n' "$py" "$name" "$*"
  else
    "$py" - "$@"
  fi
}

export HF_HOME=$R/.cache/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 GIT_TERMINAL_PROMPT=0
export UV_CACHE_DIR=$R/.cache/uv UV_PYTHON_INSTALL_DIR=$R/.cache/python UV_TOOL_DIR=$R/.cache/uvtools
export UV_PYTHON_BIN_DIR=$R/.cache/pybin UV_TOOL_BIN_DIR=$R/.cache/uvtoolbin
UV=$R/.cache/uvenv/bin/uv
HFCLI=("$UV" tool run --from "huggingface_hub==0.32.3" huggingface-cli download)

bootstrap() {
  [[ -n $DRY ]] || mkdir -p "$R/.cache" "$E" "$CK" "$AS"
  if [[ ! -x $UV ]]; then
    x python3 -m venv "$R/.cache/uvenv" || fail "python3 -m venv"
    x "$R/.cache/uvenv/bin/pip" install -q "uv==0.9.5" || fail "uv"
  fi
}

# clone URL DIR COMMIT: clone once into external/DIR at COMMIT
clone() {
  if [[ -d $E/$2/.git ]]; then
    log "$2 present @ $(git -C "$E/$2" rev-parse --short HEAD)"
    return
  fi
  x git -c credential.helper= clone -q "$1" "$E/$2" || fail "clone $2"
  x git -C "$E/$2" checkout -q "$3" || fail "checkout $2 $3"
}

# hf_download REPO REVISION DEST [--include PATTERN...]
hf_download() {
  local repo=$1 rev=$2 dest=$3
  shift 3
  [[ -f $dest/.complete ]] && {
    log "$repo present"
    return
  }
  x "${HFCLI[@]}" "$repo" --revision "$rev" --local-dir "$dest" "$@" || fail "download $repo"
  x rm -rf "$dest/.cache"
  x touch "$dest/.complete"
}

tokenizer() {
  local t=$CK/openpi/big_vision/paligemma_tokenizer.model
  [[ -s $t ]] && return
  [[ -n $DRY ]] || mkdir -p "$(dirname "$t")"
  x curl -fsSL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model -o "$t" || fail "tokenizer"
}

# Shared by every component: OpenPI (its websocket client is installed in every virtualenv) and the official AAC code
# (the aac arms call it).
base() {
  bootstrap
  clone https://github.com/Physical-Intelligence/openpi.git openpi 215abfb217dbac7d5f1273282331b9b1866c0479
  clone https://github.com/Adaptive-Action-Chunking/libero.git aac-libero ff8c8e421f7805b5845a72d07fbd8f1171df74bf
  tokenizer
}

# .venv-openpi (Python 3.11): the π0.5 / π0 policy servers of VLABench and LIBERO
venv_openpi() {
  local vo=$R/.venv-openpi xn=2026-11-01T00:00:00Z
  [[ -f $vo/.complete ]] && return
  x "$UV" python install 3.11 || fail "python 3.11"
  x rm -rf "$vo"
  x "$UV" venv -q --python 3.11 --python-preference only-managed "$vo" || fail "venv openpi"
  x "$UV" pip install -q --python "$vo/bin/python" --exclude-newer "$xn" -r "$R/tools/requirements-openpi.txt" || fail "openpi requirements"
  x "$UV" pip install -q --python "$vo/bin/python" --exclude-newer "$xn" --no-deps -e "$E/openpi/packages/openpi-client" -e "$E/openpi" \
    || fail "openpi"
  x "$UV" pip install -q --python "$vo/bin/python" --exclude-newer "$xn" --no-deps \
    "lerobot @ git+https://github.com/huggingface/lerobot@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5" || fail "lerobot"
  x "$UV" pip install -q --python "$vo/bin/python" --exclude-newer "$xn" "numpy==1.26.4" || fail "numpy"
  if [[ -z $DRY ]]; then
    local site
    site=$("$vo/bin/python" -c "import transformers, os; print(os.path.dirname(transformers.__file__))") || fail "site"
    cp -R "$E/openpi/src/openpi/models_pytorch/transformers_replace/"* "$site/" || fail "transformers_replace"
  fi
  x touch "$vo/.complete"
}

# GCS listing download of an OpenPI checkpoint (checkpoints/openpi/openpi-assets/checkpoints/NAME), size-checked
openpi_checkpoint() {
  local name=$1 dest=$CK/openpi/openpi-assets/checkpoints/$1
  [[ -f $dest/.complete ]] && {
    log "$name present"
    return
  }
  if [[ -n $DRY ]]; then
    printf '+ download gs://openpi-assets/checkpoints/%s -> %s (file list and sizes from the GCS JSON API)\n' "$name" "$dest"
    return
  fi
  mkdir -p "$dest"
  local list
  list=$(curl -fsS "https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints/$name/&fields=items(name,size)") \
    || fail "list $name"
  python3 -c "import json,sys; [print(i['name'], i['size']) for i in json.loads(sys.stdin.read())['items']]" <<< "$list" \
    | while read -r obj size; do
      local f=$dest/${obj#checkpoints/"$name"/}
      [[ -f $f && $(stat -c %s "$f") == "$size" ]] && continue
      mkdir -p "$(dirname "$f")"
      curl -fsS --retry 3 "https://storage.googleapis.com/openpi-assets/$obj" -o "$f.part" && mv "$f.part" "$f" \
        || fail "download $obj"
      [[ $(stat -c %s "$f") == "$size" ]] || fail "size mismatch $obj"
    done || exit 1
  touch "$dest/.complete"
  log "$name: $(du -sh "$dest" | cut -f1)"
}

vlabench() {
  base
  clone https://github.com/OpenMOSS/VLABench.git VLABench cf588fe60c0c7282174fe979f5913170cfe69017
  clone https://github.com/motion-planning/rrt-algorithms.git rrt-algorithms 14e4796
  venv_openpi
  local vv=$R/.venv-vlabench xn=2026-11-18T00:00:00Z
  if [[ ! -f $vv/.complete ]]; then
    x "$UV" python install 3.10 || fail "python 3.10"
    x rm -rf "$vv"
    x "$UV" venv -q --python 3.10 --python-preference only-managed "$vv" || fail "venv vlabench"
    x "$UV" pip install -q --python "$vv/bin/python" --exclude-newer "$xn" "mujoco==3.2.2" "dm_control==1.0.22" "numpy==1.25.0" \
      "scipy==1.14.0" "h5py==3.11.0" "gym==0.26.2" "gymnasium==0.29.1" "mediapy==1.2.0" "open3d==0.18.0" \
      opencv-python-headless colorlog colorama pyyaml tqdm imageio imageio-ffmpeg gdown msgpack websockets matplotlib \
      scikit-learn networkx pillow tyro rtree plotly openai python-xlib || fail "vlabench requirements"
    x "$UV" pip install -q --python "$vv/bin/python" --exclude-newer "$xn" --no-deps pynput -e "$E/VLABench" -e "$E/rrt-algorithms" \
      -e "$E/openpi/packages/openpi-client" || fail "vlabench editable"
    x touch "$vv/.complete"
  fi
  local inc=(--include "params/*" "assets/*" "_CHECKPOINT_METADATA" "README.md")
  hf_download VLABench/pi05-primitive-10task f658a8bec801aab960fe0ceab370a123b31c1837 \
    "$CK/vlabench/pi05-primitive-10task" "${inc[@]}"
  hf_download VLABench/pi0-primitive-10task 1ad73753a74d5cd97e67856664350f3f0baa21dc \
    "$CK/vlabench/pi0-primitive-10task" "${inc[@]}"
  # assets: object meshes (obj.zip, 4.6 GB) and scenes (scenes.zip, 1 GB) from the VLABench release, linked into the tree
  local d=$AS/vlabench
  [[ -n $DRY ]] || mkdir -p "$d"
  for pair in "obj:1ldEMZua2OzXHJTYTCP0IGVU1aFYBCMu-" "scene:1KdReRkibJClBHHD32jz_wTkaBzhEJ9Kw"; do
    local name=${pair%%:*} id=${pair#*:}
    local f=$d/$name.zip
    [[ -f $f.complete ]] && continue
    if [[ -z $DRY && -f $f ]] && unzip -tq "$f" > /dev/null 2>&1; then
      log "$name.zip supplied by hand"
    else
      x rm -f "$f"
      x "$UV" tool run --from "gdown==5.2.0" gdown "https://drive.google.com/uc?id=$id" -O "$f" \
        || fail "gdown $name (Google Drive may refuse when its daily quota is used up: rerun later, or download it in a browser to $f)"
    fi
    x unzip -q -o "$f" -d "$d" || fail "unzip $name"
    x touch "$f.complete"
  done
  local a=$E/VLABench/VLABench/assets
  for s in obj scenes; do
    [[ -n $DRY || -d $d/$s ]] || fail "assets/$s missing after unzip"
    if [[ -e $a/$s && ! -L $a/$s ]]; then x mv "$a/$s" "$a/$s.git"; fi
    x ln -sfn "$d/$s" "$a/$s"
  done
  x env JAX_PLATFORMS=cpu "$R/.venv-openpi/bin/python" -c "import sys; sys.path[:0] = ['$R/flowbased_aac', \
'$R/adaptive_action_chunking/tools']; import serve_pi05_multisample, flowbased_aac.vlabench.serve; print('openpi env ok')" \
    || fail "openpi imports"
  x "$vv/bin/python" -c "import mujoco, dm_control, VLABench, openpi_client; print('vlabench env ok')" \
    || fail "vlabench imports"
  log "vlabench ready"
}

# .venv-libero (Python 3.11): LIBERO and LIBERO-PRO clients
venv_libero() {
  local vl=$R/.venv-libero xn=2026-11-01T00:00:00Z
  [[ -f $vl/.complete ]] && return
  x "$UV" python install 3.11 || fail "python 3.11"
  x rm -rf "$vl"
  x "$UV" venv -q --python 3.11 --python-preference only-managed "$vl" || fail "venv libero"
  local req=$R/.cache/requirements-libero.txt
  [[ -n $DRY ]] || grep -v '^robosuite' "$R/tools/requirements-libero.txt" > "$req"
  x "$UV" pip install -q --python "$vl/bin/python" --exclude-newer "$xn" --index-strategy unsafe-best-match "setuptools<70" wheel \
    -r "$req" || fail "libero requirements"
  x "$UV" pip install -q --python "$vl/bin/python" --exclude-newer "$xn" --no-deps robosuite==1.4.1 pynput || fail "robosuite"
  x "$UV" pip install -q --python "$vl/bin/python" --exclude-newer "$xn" numba pillow six python-xlib "dm-tree>=0.1.8" || fail "extras"
  x "$UV" pip install -q --python "$vl/bin/python" --exclude-newer "$xn" --no-deps -e "$E/LIBERO" -e "$E/openpi/packages/openpi-client" \
    || fail "libero editable"
  x touch "$vl/.complete"
}

libero() {
  base
  clone https://github.com/Lifelong-Robot-Learning/LIBERO.git LIBERO 8f1084e3132a39270c3a13ebe37270a43ece2a01
  x touch "$E/LIBERO/libero/__init__.py"
  venv_openpi
  venv_libero
  openpi_checkpoint pi05_libero
  openpi_checkpoint pi0_libero
  x "$R/.venv-libero/bin/python" "$R/tools/download_libero.py" --suite libero_10 || fail "LIBERO configuration"
  x "$R/.venv-libero/bin/python" -c "import robosuite, mujoco, bddl, openpi_client; print('libero env ok')" \
    || fail "libero imports"
  log "libero ready"
}

# LIBERO-PRO: the official code (pinned) and the object / environment perturbations of LIBERO-10 generated with its own
# generator (seed 7, 50 initial states per task), renamed to the registered suites libero_10_object / libero_10_env.
# The generator renders, so it needs a GPU with EGL.
liberopro() {
  libero
  local lp=$E/LIBERO-PRO
  local p=$lp/libero/libero py=$R/.venv-libero/bin/python
  if [[ -f $lp/.complete ]]; then
    log "LIBERO-PRO present"
    return
  fi
  x rm -rf "$lp"
  clone https://github.com/Zxy-MLlab/LIBERO-PRO.git LIBERO-PRO eafdb809426b13153aa1e4c42d6601844217dfec
  x touch "$lp/libero/__init__.py"
  # upstream bug at this commit: libero_ood/ood_object.yaml has an empty key that makes the file unparsable
  x sed -i -E 's/^(\s+):\r?$/\1unnamed_object:/' "$lp/libero_ood/ood_object.yaml"
  [[ -n $DRY ]] || mkdir -p "$R/.libero-pro" "$R/data/libero_datasets"
  if [[ -z $DRY ]]; then
    printf 'benchmark_root: %s\nbddl_files: %s\ninit_states: %s\ndatasets: %s\nassets: %s\n' \
      "$p" "$p/bddl_files" "$p/init_files" "$R/data/libero_datasets" "$p/assets" > "$R/.libero-pro/config.yaml"
  fi
  export LIBERO_CONFIG_PATH=$R/.libero-pro PYTHONPATH=$lp MUJOCO_GL=${MUJOCO_GL:-egl}
  for kind in object env; do
    x rm -rf "$p/bddl_files/libero_10_temp" "$p/init_files/libero_10_temp"
    (
      [[ -n $DRY ]] || cd "$lp" || exit 1
      pyrun "$py" "generate libero_10_$kind" "$kind" "$p" "$lp" "$R"
    ) << 'PY' || fail "generate $kind"
import os, random, sys, yaml
kind, P, LP, ROOT = sys.argv[1:5]
sys.path.insert(0, LP)
sys.path.insert(0, os.path.join(ROOT, "flowbased_aac"))
import perturbation
from flowbased_aac.liberopro_objects import replace_objects


def safe_perturb(self, task_suite_name, task_name, seed=None):
    """upstream's random choice (same seed, same order), applied collision-safe (flowbased_aac/liberopro_objects.py)"""
    if seed is not None:
        random.seed(seed)
    task_cfg = self.config.get(task_suite_name, {}).get(task_name, {}) or {}
    mapping = {k: random.choice(v) for k, v in task_cfg.items() if v}
    if not mapping:
        return self.parser.file_content
    out, applied, skipped = replace_objects(self.parser.file_content, mapping)
    print(f"[object] {task_name}: applied {applied} skipped {skipped}", flush=True)
    return out


perturbation.ObjectReplacePerturbator.perturb = safe_perturb
cfg = yaml.safe_load(open(os.path.join(LP, "evaluation_config.yaml")))
cfg.update(bddl_files_path=f"{P}/bddl_files/libero_10", script_path=f"{LP}/notebooks/generate_init_states.py",
           init_file_dir=f"{P}/init_files/", task_suite_name="libero_10", seed=7,
           use_environment=kind == "env", use_object=kind == "object", use_swap=False, use_language=False, use_task=False)
cfg["ood_task_configs"] = {k: os.path.join(LP, v) for k, v in cfg["ood_task_configs"].items()}
perturbation.create_env(configs=cfg)
PY
    x rm -rf "$p/bddl_files/libero_10_$kind" "$p/init_files/libero_10_$kind"
    x mv "$p/bddl_files/libero_10_temp" "$p/bddl_files/libero_10_$kind" || fail "rename $kind"
    x mv "$p/init_files/libero_10_temp" "$p/init_files/libero_10_$kind" || fail "rename $kind"
  done
  pyrun "$py" "check libero_10_object / libero_10_env" "$lp" << 'PY' || fail "LIBERO-PRO check"
import os, sys
sys.path.insert(0, sys.argv[1])
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
ok = True
for name in ("libero_10_object", "libero_10_env"):
    suite = benchmark.get_benchmark_dict()[name]()
    for i in range(suite.n_tasks):
        task = suite.get_task(i)
        inits = suite.get_task_init_states(i)
        env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                                 camera_heights=256, camera_widths=256)
        env.seed(7)
        env.reset()
        img = env.set_init_state(inits[0])["agentview_image"]
        env.close()
        good = len(inits) >= 50 and img.mean() > 5 and img.std() > 5
        ok &= good
        print(f"{name} task {i}: {len(inits)} inits, render mean {img.mean():.1f} {'ok' if good else 'BAD'}")
sys.exit(0 if ok else 1)
PY
  x touch "$lp/.complete"
  log "liberopro ready"
}

robocasa() {
  base
  clone https://github.com/ARISE-Initiative/robosuite.git robosuite 5ce6643f
  clone https://github.com/robocasa/robocasa.git robocasa365 3443cdf
  local vr=$R/.venv-robocasa xn=2026-11-05T00:00:00Z
  if [[ ! -f $vr/.complete ]]; then
    x "$UV" python install 3.12 || fail "python 3.12"
    x rm -rf "$vr"
    x "$UV" venv -q --python 3.12 --python-preference only-managed "$vr" || fail "venv robocasa"
    # torch from the PyTorch index, pinned exactly (that index publishes no upload times for --exclude-newer)
    x "$UV" pip install -q --python "$vr/bin/python" torch==2.7.1 torchvision==0.22.1 \
      --index-url https://download.pytorch.org/whl/cu128 || fail "torch"
    x "$UV" pip install -q --python "$vr/bin/python" --exclude-newer "$xn" -r "$R/tools/requirements-robocasa.txt" || fail "robocasa requirements"
    x "$UV" pip install -q --python "$vr/bin/python" --exclude-newer "$xn" --no-deps pynput || fail "pynput"
    x "$UV" pip install -q --python "$vr/bin/python" --exclude-newer "$xn" --no-deps -e "$E/robosuite" -e "$E/robocasa365" \
      -e "$E/openpi/packages/openpi-client" || fail "robocasa editable"
    x touch "$vr/.complete"
  fi
  local c=$CK/lerobot/pi05_robocasa
  hf_download lerobot/pi05_robocasa 3206f64542999b9c57b17df73e6f7729eb0849e8 "$c"
  if [[ -z $DRY ]]; then
    # a corrupted copy once had an all-zero normalizer file: check the download is not one
    python3 - "$c" << 'PY' || fail "pi05_robocasa checkpoint incomplete or corrupt"
import os, sys
c = sys.argv[1]
size = os.path.getsize(os.path.join(c, "model.safetensors"))
nonzero = sum(1 for b in open(os.path.join(c, "policy_preprocessor_step_3_normalizer_processor.safetensors"), "rb").read() if b)
sys.exit(0 if size == 9354050752 and nonzero > 100 else 1)
PY
  fi
  # the six RoboCasa365 asset archives (robocasa/scripts/download_kitchen_assets.py at 3443cdf), extracted where that
  # script extracts them: textures, generative textures and fixtures under models/assets, objects under models/assets/objects
  local d=$AS/robocasa m=$E/robocasa365/robocasa/models/assets
  [[ -n $DRY ]] || mkdir -p "$d"
  for pair in textures:4i85ileasdvstmlln5sbvzptz7keuoy1:. generative_textures:ebaad09k82tmfmlq6ohdkmrh8izl9vn5:. \
    fixtures_lightwheel:idbncsadpnaz1jfl4i6m8qejawk7p9pi:. objaverse:03eionyo8fk3a9dsksq9jb8du5lqfw8h:objects \
    aigen_objs:nwi1vrn5pgbo95kushkasa3nx1i012ff:objects objects_lightwheel:vckqvvkh1z8t69k8qcpcmee6k66stii4:objects; do
    IFS=: read -r name id sub <<< "$pair"
    local f=$d/$name.zip
    [[ -f $f.complete ]] && continue
    x curl -fL --retry 3 --retry-delay 20 -sS -o "$f" "https://utexas.box.com/shared/static/$id.zip" || fail "download $name"
    x unzip -tq "$f" || fail "$name.zip is corrupt"
    [[ -n $DRY ]] || mkdir -p "$m/$sub"
    x unzip -qo "$f" -d "$m/$sub" || fail "unzip $name"
    x touch "$f.complete"
  done
  x "$vr/bin/python" -c "import torch, lerobot, robosuite, robocasa, mujoco; print('robocasa env ok')" || fail "robocasa imports"
  log "robocasa ready"
}

groot() {
  base
  local vg=$R/.venv-groot xn=2026-12-01T00:00:00Z
  if [[ ! -f $vg/.complete ]]; then
    x "$UV" python install 3.12 || fail "python 3.12"
    x rm -rf "$vg"
    x "$UV" venv -q --python 3.12 --python-preference only-managed "$vg" || fail "venv groot"
    x "$UV" pip install -q --python "$vg/bin/python" torch==2.7.1 torchvision==0.22.1 \
      --index-url https://download.pytorch.org/whl/cu128 || fail "torch"
    x "$UV" pip install -q --python "$vg/bin/python" --exclude-newer "$xn" "lerobot[groot]==0.6.1" websockets msgpack huggingface_hub \
      || fail "lerobot[groot]"
    x "$UV" pip install -q --python "$vg/bin/python" --exclude-newer "$xn" --no-deps -e "$E/openpi/packages/openpi-client" || fail "openpi-client"
    x touch "$vg/.complete"
  fi
  local g=$CK/groot
  hf_download nvidia/gr00t17-lerobot-libero_10-640 5ee08ab09fac5c5ef2388a14c882ea825ac861db "$g/gr00t17-lerobot-libero_10-640"
  hf_download nvidia/GR00T-N1.7-3B 373d34e2723d928870157d07dc216a19a624b5bb "$g/GR00T-N1.7-3B"
  # The backbone's tokenizer and processor files: LeRobot builds them from nvidia/Cosmos-Reason2-2B, which is gated; its
  # nine processor files have the same git blob ids as those of Qwen/Qwen3-VL-2B-Instruct (ungated), so they come from there.
  local inc=(--include chat_template.json config.json generation_config.json merges.txt preprocessor_config.json
    tokenizer.json tokenizer_config.json video_preprocessor_config.json vocab.json)
  hf_download Qwen/Qwen3-VL-2B-Instruct 89644892e4d85e24eaac8bacfd4f463576704203 "$g/cosmos_reason2_processor" "${inc[@]}"
  x "$vg/bin/python" -c "import torch, lerobot, openpi_client; from lerobot.policies.groot.modeling_groot import GrootPolicy; \
print('groot env ok')" || fail "groot imports"
  log "groot ready"
}

check() {
  local ok=0 miss=0
  item() {  # item LABEL PATH
    if [[ -e $2 ]]; then
      printf '  [ok]      %s\n' "$1"
      ok=$((ok + 1))
    else
      printf '  [missing] %s  (%s)\n' "$1" "${2#"$R"/}"
      miss=$((miss + 1))
    fi
  }
  echo "repository: $R"
  echo "vlabench:"
  item ".venv-openpi" "$R/.venv-openpi/.complete"
  item ".venv-vlabench" "$R/.venv-vlabench/.complete"
  item "external/VLABench" "$E/VLABench/.git"
  item "external/aac-libero" "$E/aac-libero/.git"
  item "π0.5 checkpoint" "$CK/vlabench/pi05-primitive-10task/.complete"
  item "π0 checkpoint" "$CK/vlabench/pi0-primitive-10task/.complete"
  item "PaliGemma tokenizer" "$CK/openpi/big_vision/paligemma_tokenizer.model"
  item "assets (obj, scenes)" "$E/VLABench/VLABench/assets/scenes/"
  echo "libero:"
  item ".venv-libero" "$R/.venv-libero/.complete"
  item "external/LIBERO" "$E/LIBERO/.git"
  item ".libero/config.yaml" "$R/.libero/config.yaml"
  item "π0.5 checkpoint" "$CK/openpi/openpi-assets/checkpoints/pi05_libero/.complete"
  item "π0 checkpoint" "$CK/openpi/openpi-assets/checkpoints/pi0_libero/.complete"
  echo "liberopro:"
  item "external/LIBERO-PRO (with libero_10_object, libero_10_env)" "$E/LIBERO-PRO/.complete"
  echo "robocasa:"
  item ".venv-robocasa" "$R/.venv-robocasa/.complete"
  item "external/robocasa365" "$E/robocasa365/.git"
  item "π0.5 checkpoint" "$CK/lerobot/pi05_robocasa/.complete"
  item "assets (6 archives)" "$AS/robocasa/objects_lightwheel.zip.complete"
  echo "groot:"
  item ".venv-groot" "$R/.venv-groot/.complete"
  item "GR00T N1.7 LIBERO-10 policy" "$CK/groot/gr00t17-lerobot-libero_10-640/.complete"
  item "GR00T N1.7 base model" "$CK/groot/GR00T-N1.7-3B/.complete"
  item "backbone processor files" "$CK/groot/cosmos_reason2_processor/.complete"
  echo "$ok present, $miss missing"
}

usage() {
  sed -n '2,6p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 2
}

(($#)) || usage
for c in "$@"; do
  case $c in
    vlabench | libero | liberopro | robocasa | groot | check) ;;
    all) ;;
    -h | --help) usage ;;
    *)
      echo "unknown component: $c"
      usage
      ;;
  esac
done
for c in "$@"; do
  case $c in
    all)
      vlabench
      liberopro
      robocasa
      groot
      ;;
    *) "$c" ;;
  esac
done
