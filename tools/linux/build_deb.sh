#!/bin/sh
#
# BoxBlade's .deb, built in WSL (Windows) or on any Debian/Ubuntu as root:
#   wsl -d Debian -u root -- sh tools/linux/build_deb.sh
# It builds in a Debian 12 (bookworm) chroot, ChromeOS's Linux container, so
# the binary runs there and on anything newer. Out: build/deb/boxblade_<version>_amd64.deb.
# The chroot (/srv/bookworm: compilers, SDL's X11/Wayland headers, CMake and
# Ninja from pip, Clang 20 and libc++ from apt.llvm.org, vcpkg, slangc) is made
# the first time.
set -e
SRC=$(cd "$(dirname "$0")/../.." && pwd)
export DEBIAN_FRONTEND=noninteractive
R=/srv/bookworm
SLANG=2026.17
if [ ! -x $R/opt/slang/bin/slangc ]; then
  apt-get update -qq
  apt-get install -y -qq debootstrap >/dev/null
  [ -x $R/bin/bash ] || debootstrap --variant=minbase bookworm $R http://deb.debian.org/debian >/dev/null
fi
mountpoint -q $R/proc || mount -t proc proc $R/proc
mountpoint -q $R/dev || mount --bind /dev $R/dev
cp /etc/resolv.conf $R/etc/resolv.conf
chroot $R sh -c "
set -e
export DEBIAN_FRONTEND=noninteractive
if [ ! -x /usr/bin/clang++-20 ]; then
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends curl ca-certificates gnupg >/dev/null
  curl -sSL https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor > /usr/share/keyrings/llvm.gpg
  echo 'deb [signed-by=/usr/share/keyrings/llvm.gpg] http://apt.llvm.org/bookworm/ llvm-toolchain-bookworm-20 main' > /etc/apt/sources.list.d/llvm.list
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends clang-20 libc++-20-dev libc++abi-20-dev >/dev/null
fi
if [ ! -x /opt/slang/bin/slangc ]; then
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends build-essential git curl ca-certificates zip unzip tar pkg-config \
    python3 python3-venv autoconf automake autoconf-archive libtool libltdl-dev bison flex dpkg-dev file \
    libx11-dev libxext-dev libxrandr-dev libxcursor-dev libxfixes-dev libxi-dev libxss-dev libxtst-dev \
    libxkbcommon-dev libwayland-dev wayland-protocols libdecor-0-dev libegl1-mesa-dev libgl-dev \
    libdbus-1-dev libibus-1.0-dev libudev-dev libasound2-dev libpulse-dev libdrm-dev libgbm-dev >/dev/null
  [ -x /opt/py/bin/cmake ] || { python3 -m venv /opt/py && /opt/py/bin/pip install -q cmake ninja; }
  [ -x /opt/vcpkg/vcpkg ] || { git clone -q https://github.com/microsoft/vcpkg /opt/vcpkg && /opt/vcpkg/bootstrap-vcpkg.sh -disableMetrics >/dev/null; }
  mkdir -p /opt/slang && cd /opt/slang
  curl -sSL -o slang.tgz https://github.com/shader-slang/slang/releases/download/v$SLANG/slang-$SLANG-linux-x86_64.tar.gz
  tar xzf slang.tgz && rm slang.tgz
fi
"
# The working tree (not build/ or .git) into the chroot, then built there.
mkdir -p $R/src/BXBE
tar -C "$SRC" --exclude=./build --exclude=./.git -cf - . | tar -C $R/src/BXBE -xf -
chroot $R sh -c "
set -e
export VCPKG_ROOT=/opt/vcpkg PATH=/opt/py/bin:/opt/slang/bin:\$PATH
cd /src/BXBE
cmake --preset linux --fresh -DBXBE_DEV=OFF >/dev/null
cmake --build --preset linux
./build/linux/Release/bxbe_tests | tail -2
cd build/linux && cpack -G DEB | tail -1
"
mkdir -p "$SRC/build/deb"
cp $R/src/BXBE/build/linux/boxblade_*.deb "$SRC/build/deb/"
ls -l "$SRC/build/deb/"
