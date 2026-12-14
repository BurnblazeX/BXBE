#!/usr/bin/env python3
"""BoxBlade's APK: builds libmain.so for arm64 Android and packs it.

    python tools/android/build_apk.py [--skip-native] [--install] [--release]

No Gradle: the SDK's own tools do it. CMake (the `android` preset, through
vcpkg) builds libmain.so and the shaders; then SDL's Java glue (from the
SDL source vcpkg downloaded, the same version) and BXBEActivity are compiled
and dexed, aapt2 links the manifest with the shaders, levels and art as APK
assets (files.txt lists them for unpackApk in src/main.cpp), and the APK is
aligned and signed with a debug key kept outside the repo.

Finds: the SDK at ANDROID_HOME (else B:/Programs/Android/Sdk), its newest NDK,
build-tools and platform; Java at JAVA_HOME (else on PATH); vcpkg at
VCPKG_ROOT (else C:/vcpkg); Ninja on PATH or Visual Studio's. --install puts
it on a phone over USB (adb, with USB debugging on). --release builds with
BXBE_DEV off (as the .deb does): no control channel, perf graph or asset
watching by default, for an APK that leaves the dev phones.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUILD = os.path.join(ROOT, 'build', 'android')
MIN_SDK = 28  # SDL needs iconv, in Android's libc from 9 (API 28)


def newest(pattern):
    found = sorted(glob.glob(pattern), key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', p)])
    if not found:
        sys.exit(f'not found: {pattern}')
    return found[-1]


def run(cmd, **kw):
    print('>', ' '.join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def tool(path):
    """A build-tools or NDK program: .exe or .bat on Windows."""
    for ext in ('', '.exe', '.bat'):
        if os.path.exists(path + ext):
            return path + ext
    sys.exit(f'not found: {path}')


def version():
    text = open(os.path.join(ROOT, 'src', 'version.h'), encoding='utf-8').read()
    name = re.search(r'VERSION = "([^"]+)"', text).group(1)
    m = re.fullmatch(r'([ABCR])(\d+)//(\d+)([a-z]?)', name)
    stage = 'ABCR'.index(m.group(1)) + 1
    hotfix = ord(m.group(4)) - ord('a') + 1 if m.group(4) else 0
    code = stage * 1_000_000 + int(m.group(2)) * 10_000 + int(m.group(3)) * 100 + hotfix
    return name, code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-native', action='store_true', help="don't run CMake (libmain.so is already built)")
    ap.add_argument('--install', action='store_true', help='install on the phone over USB (adb)')
    ap.add_argument('--release', action='store_true', help='BXBE_DEV off: no control channel or dev defaults')
    args = ap.parse_args()

    sdk = os.environ.get('ANDROID_HOME') or 'B:/Programs/Android/Sdk'
    ndk = os.environ.get('ANDROID_NDK_HOME') or newest(os.path.join(sdk, 'ndk', '*'))
    build_tools = newest(os.path.join(sdk, 'build-tools', '*'))
    android_jar = newest(os.path.join(sdk, 'platforms', 'android-*', 'android.jar'))
    target_sdk = int(re.search(r'android-(\d+)', android_jar).group(1))
    vcpkg = os.environ.get('VCPKG_ROOT') or 'C:/vcpkg'
    env = dict(os.environ, ANDROID_HOME=sdk, ANDROID_NDK_HOME=ndk, VCPKG_ROOT=vcpkg)
    java_home = os.environ.get('JAVA_HOME') or newest('C:/Program Files/Java/jdk-*')
    env['JAVA_HOME'] = java_home
    env['PATH'] = os.path.join(java_home, 'bin') + os.pathsep + env['PATH']
    if not shutil.which('ninja', path=env['PATH']):
        vs_ninja = glob.glob('C:/Program Files/Microsoft Visual Studio/*/*/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja')
        if vs_ninja:
            env['PATH'] = vs_ninja[-1] + os.pathsep + env['PATH']
    name, code = version()
    print(f'BoxBlade {name} (version code {code}), NDK {os.path.basename(ndk)}, '
          f'build-tools {os.path.basename(build_tools)}, android-{target_sdk}')

    # 1. libmain.so, the shaders, levels and art.
    if not args.skip_native:
        run(['cmake', '--preset', 'android', f"-DBXBE_DEV={'OFF' if args.release else 'ON'}"], cwd=ROOT, env=env)
        run(['cmake', '--build', '--preset', 'android'], cwd=ROOT, env=env)
    out = os.path.join(BUILD, 'Release')
    lib = os.path.join(BUILD, 'libmain.so')
    if not os.path.exists(lib):
        sys.exit(f'no {lib}: build without --skip-native')

    work = os.path.join(BUILD, 'apk')
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)

    # 2. The assets, and files.txt listing them after a stamp line.
    assets = os.path.join(work, 'assets')
    listed = []
    for folder in ('shaders', 'levels', 'assets'):
        src = os.path.join(out, folder)
        if not os.path.isdir(src):
            sys.exit(f'no {src}')
        for dirpath, _, files in os.walk(src):
            for f in sorted(files):
                rel = os.path.relpath(os.path.join(dirpath, f), out).replace('\\', '/')
                os.makedirs(os.path.join(assets, os.path.dirname(rel)), exist_ok=True)
                shutil.copy2(os.path.join(dirpath, f), os.path.join(assets, rel))
                listed.append(rel)
    with open(os.path.join(assets, 'files.txt'), 'w', newline='\n', encoding='utf-8') as f:
        f.write(f'{name} {time.strftime("%Y%m%d-%H%M%S")}\n' + '\n'.join(sorted(listed)) + '\n')
    print(f'{len(listed)} asset files')

    # 3. Java: SDL's glue at libmain.so's SDL version, and BXBEActivity.
    cfg = newest(os.path.join(BUILD, 'vcpkg_installed', 'arm64-android', 'share', 'sdl3', 'SDL3ConfigVersion.cmake'))
    sdl_version = re.search(r'set\(PACKAGE_VERSION "([^"]+)"\)', open(cfg, encoding='utf-8').read()).group(1)
    tarball = os.path.join(vcpkg, 'downloads', f'libsdl-org-SDL-release-{sdl_version}.tar.gz')
    java_src = os.path.join(work, 'java')
    with tarfile.open(tarball) as t:
        for m in t.getmembers():
            if '/android-project/app/src/main/java/org/libsdl/app/' in m.name and m.name.endswith('.java'):
                dest = os.path.join(java_src, 'org', 'libsdl', 'app', os.path.basename(m.name))
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with t.extractfile(m) as src, open(dest, 'wb') as d:
                    d.write(src.read())
    sources = glob.glob(os.path.join(java_src, '**', '*.java'), recursive=True)
    sources += glob.glob(os.path.join(ROOT, 'tools', 'android', 'java', '**', '*.java'), recursive=True)
    classes = os.path.join(work, 'classes')
    run([tool(os.path.join(java_home, 'bin', 'javac')), '-nowarn', '-Xlint:none', '--release', '17', '-encoding', 'UTF-8', '-cp', android_jar,
         '-d', classes, *sources], env=env)
    class_files = glob.glob(os.path.join(classes, '**', '*.class'), recursive=True)
    dex = os.path.join(work, 'dex')
    os.makedirs(dex)
    run([tool(os.path.join(build_tools, 'd8')), '--release', '--min-api', MIN_SDK, '--lib', android_jar,
         '--output', dex, *class_files], env=env)

    # 4. The manifest and assets, then the code and libmain.so (stripped).
    manifest = os.path.join(work, 'AndroidManifest.xml')
    text = open(os.path.join(ROOT, 'tools', 'android', 'AndroidManifest.xml'), encoding='utf-8').read()
    open(manifest, 'w', encoding='utf-8').write(text.replace('@VERSION_CODE@', str(code)).replace('@VERSION_NAME@', name))
    unsigned = os.path.join(work, 'unsigned.apk')
    run([tool(os.path.join(build_tools, 'aapt2')), 'link', '-o', unsigned, '--manifest', manifest, '-I', android_jar,
         '-A', assets, '--min-sdk-version', MIN_SDK, '--target-sdk-version', target_sdk], env=env)
    stripped = os.path.join(work, 'libmain.so')
    strip = tool(os.path.join(newest(os.path.join(ndk, 'toolchains', 'llvm', 'prebuilt', '*')), 'bin', 'llvm-strip'))
    run([strip, '--strip-unneeded', '-o', stripped, lib])
    with zipfile.ZipFile(unsigned, 'a', zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(dex, 'classes.dex'), 'classes.dex')
        z.write(stripped, 'lib/arm64-v8a/libmain.so')

    # 5. Aligned and signed, with a debug key outside the repo.
    aligned = os.path.join(work, 'aligned.apk')
    run([tool(os.path.join(build_tools, 'zipalign')), '-p', '-f', '4', unsigned, aligned])
    keystore = os.path.join(os.path.dirname(sdk.rstrip('/\\')), 'bxbe-debug.keystore')
    if not os.path.exists(keystore):
        run([tool(os.path.join(java_home, 'bin', 'keytool')), '-genkeypair', '-keystore', keystore, '-alias', 'bxbe', '-keyalg', 'RSA', '-keysize', '2048',
             '-validity', '10000', '-storepass', 'android', '-keypass', 'android', '-dname', 'CN=BoxBlade debug'], env=env)
    apk = os.path.join(BUILD, f'BoxBlade-{name.replace("//", "-")}.apk')
    run([tool(os.path.join(build_tools, 'apksigner')), 'sign', '--ks', keystore, '--ks-key-alias', 'bxbe',
         '--ks-pass', 'pass:android', '--key-pass', 'pass:android', '--out', apk, aligned], env=env)
    run([tool(os.path.join(build_tools, 'apksigner')), 'verify', apk], env=env)
    print(f'\n{apk} ({os.path.getsize(apk) / 1048576:.1f} MB)')

    if args.install:
        run([tool(os.path.join(sdk, 'platform-tools', 'adb')), 'install', '-r', apk], env=env)


if __name__ == '__main__':
    main()
