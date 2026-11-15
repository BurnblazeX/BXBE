package com.boxblade.bxbe;

import org.libsdl.app.SDLActivity;

// BoxBlade on Android: SDL's activity, loading libmain.so (the engine, with
// SDL linked in statically) and calling its main.
public class BXBEActivity extends SDLActivity {
    @Override
    protected String[] getLibraries() {
        return new String[] {"main"};
    }
}
