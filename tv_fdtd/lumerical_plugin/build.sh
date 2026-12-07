#!/usr/bin/env bash
# Builds the plugin and its test harness. Install (needs root):
#   sudo cp libtvdrude.so /opt/lumerical/v252/bin/plugins/materials/
set -euo pipefail
cd "$(dirname "$0")"
g++ -O2 -std=c++17 -fPIC -shared -Wall -Wextra -o libtvdrude.so tvdrude.cpp
g++ -O2 -std=c++17 -Wall -Wextra -o test_harness test_harness.cpp -ldl
