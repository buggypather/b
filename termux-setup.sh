#!/data/data/com.termux/files/usr/bin/sh
# Set up lbrt in Termux on an Android phone. Run:  sh termux-setup.sh
# Untested on a real phone as of December 2026: please report what breaks.
set -e
pkg update -y
pkg install -y python python-numpy clang libomp git
echo
echo "Optional, only for 'python -m lbrt chat' (it has no Android wheel, so pip builds it from source with Rust;"
echo "that can take a long time and a lot of memory):"
echo "    pkg install -y rust binutils && pip install tokenizers"
echo
echo "Now check this phone and time the kernel:"
python -m lbrt info
python -m lbrt bench --size 2048
