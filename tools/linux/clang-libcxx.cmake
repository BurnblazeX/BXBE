# Linux builds for the .deb (tools/linux/build_deb.sh): Clang with libc++, in a
# Debian 12 chroot. Debian 12's GCC 12 has no <format>; libc++ does, and it's
# linked in statically, so the game needs nothing past what Debian 12 has.
set(CMAKE_C_COMPILER clang-20)
set(CMAKE_CXX_COMPILER clang++-20)
set(CMAKE_CXX_FLAGS_INIT "-stdlib=libc++")
set(BXBE_LIBCXX_LINK "-stdlib=libc++ -static-libstdc++ -l:libc++abi.a -pthread")
set(CMAKE_EXE_LINKER_FLAGS_INIT "${BXBE_LIBCXX_LINK}")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "${BXBE_LIBCXX_LINK}")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "${BXBE_LIBCXX_LINK}")
