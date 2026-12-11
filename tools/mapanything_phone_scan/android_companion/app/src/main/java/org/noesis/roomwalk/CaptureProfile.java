package org.noesis.roomwalk;

/** Default release profile. build.py substitutes an explicit experimental profile
 * in its temporary build directory; no camera mode is negotiated silently. */
final class CaptureProfile {
    static final String ID = "legacy-8k30";
    static final int WIDTH = 7680, HEIGHT = 4320, FPS = 30, BITRATE = 128_000_000;
    static final boolean MACHINE = false;
    static String label() { return (WIDTH == 7680 ? "8K" : "4K") + "/" + FPS; }
    private CaptureProfile() {}
}
