package com.boxblade.bxbe;

import android.os.Build;
import android.os.Bundle;
import android.view.Display;
import android.view.View;
import android.view.Window;
import android.view.WindowManager;

import org.libsdl.app.SDLActivity;

// BoxBlade on Android: SDL's activity, loading libmain.so (the engine, with
// SDL linked in statically) and calling its main.
public class BXBEActivity extends SDLActivity {
    @Override
    protected String[] getLibraries() {
        return new String[] {"main"};
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        preferFastestRefresh();
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) preferFastestRefresh();
    }

    // A phone with adaptive refresh drops a window it isn't told about to its
    // "normal" rate (60 Hz on the test phone) whenever the screen isn't
    // touched, and vsync follows it. Ask for the fastest mode at this size, and
    // (Android 15+) mark the game's surface as wanting a high rate.
    private void preferFastestRefresh() {
        Window window = getWindow();
        Display display = Build.VERSION.SDK_INT >= 30 ? getDisplay() : getWindowManager().getDefaultDisplay();
        if (window == null || display == null) return;
        Display.Mode current = display.getMode();
        Display.Mode best = current;
        for (Display.Mode m : display.getSupportedModes()) {
            if (m.getPhysicalWidth() == current.getPhysicalWidth() && m.getPhysicalHeight() == current.getPhysicalHeight()
                    && m.getRefreshRate() > best.getRefreshRate()) {
                best = m;
            }
        }
        WindowManager.LayoutParams params = window.getAttributes();
        params.preferredDisplayModeId = best.getModeId();
        params.preferredRefreshRate = best.getRefreshRate();
        window.setAttributes(params);
        if (Build.VERSION.SDK_INT >= 35 && mSurface != null) {
            mSurface.setRequestedFrameRate(View.REQUESTED_FRAME_RATE_CATEGORY_HIGH);
        }
    }
}
