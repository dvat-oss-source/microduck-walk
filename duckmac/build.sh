#!/bin/sh
# Build the C++ batched stepper against the MuJoCo 3.10.0 shipped in the venv wheel.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
MJ=$($PY -c "import mujoco,os;print(os.path.dirname(mujoco.__file__))")
EXT=$($PY -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
case "$(uname -s)" in
  Darwin)
    set -- -mcpu=native -undefined dynamic_lookup -lmujoco.3.10.0 -Wl,-headerpad_max_install_names
    ;;
  Linux)
    set -- -march=native -fPIC -pthread -l:libmujoco.so.3.10.0
    ;;
  *)
    echo "Unsupported platform: $(uname -s)" >&2
    exit 1
    ;;
esac
"${CXX:-c++}" -O3 -std=c++17 -fvisibility=hidden -shared \
  $($PY -m pybind11 --includes) -I"$MJ/include" \
  duckmac/csrc/batch.cpp -L"$MJ" -Wl,-rpath,"$MJ" "$@" \
  -o "duckmac/_batch$EXT"
if [ "$(uname -s)" = Darwin ]; then
  # The wheel's dylib has a framework install name; point at the real file.
  install_name_tool -change @rpath/mujoco.framework/Versions/A/libmujoco.3.10.0.dylib "$MJ/libmujoco.3.10.0.dylib" "duckmac/_batch$EXT"
fi
echo "built duckmac/_batch$EXT"
