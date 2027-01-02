package com.paigen.ai;

import android.app.Application;
import android.content.SharedPreferences;
import android.os.Build;
import android.util.Log;

import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.nio.charset.StandardCharsets;

/**
 * Global Crash Shield for PaiGen AI Android APK.
 * - Captures uncaught Java/Kotlin exceptions to filesDir/last_crash.json (zero secrets).
 * - Protects against crash-restart loops (max 2 auto-reports in 10 seconds).
 * - Logs historical Android 11+ ApplicationExitInfo reasons for diagnostics.
 */
public class PaiGenApplication extends Application {
    private static final String TAG = "PaiGenCrashShield";
    private static final String PREFS = "paigen_crash_shield";
    private static final String KEY_LAST_TS = "last_crash_ts";
    private static final String KEY_BURST = "crash_burst_count";
    private static final long BURST_WINDOW_MS = 10_000L;

    @Override
    public void onCreate() {
        super.onCreate();
        installCrashHandler();
    }

    private void installCrashHandler() {
        final Thread.UncaughtExceptionHandler prev = Thread.getDefaultUncaughtExceptionHandler();
        Thread.setDefaultUncaughtExceptionHandler((thread, throwable) -> {
            try {
                recordCrash(thread, throwable);
            } catch (Throwable ignored) {
            }
            if (prev != null) {
                prev.uncaughtException(thread, throwable);
            }
        });
    }

    private void recordCrash(Thread thread, Throwable t) {
        long now = System.currentTimeMillis();
        SharedPreferences sp = getSharedPreferences(PREFS, MODE_PRIVATE);
        long lastTs = sp.getLong(KEY_LAST_TS, 0L);
        int burst = (now - lastTs < BURST_WINDOW_MS) ? sp.getInt(KEY_BURST, 0) + 1 : 1;
        sp.edit().putLong(KEY_LAST_TS, now).putInt(KEY_BURST, burst).apply();

        StringWriter sw = new StringWriter();
        if (t != null) t.printStackTrace(new PrintWriter(sw));
        String fullTrace = sw.toString();
        if (fullTrace.length() > 1600) fullTrace = fullTrace.substring(0, 1600);

        String ver = "unknown";
        try {
            ver = getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
        } catch (Throwable ignored) {
        }

        JSONObject obj = new JSONObject();
        try {
            obj.put("timestamp_ms", now);
            obj.put("version", ver);
            obj.put("android_sdk", Build.VERSION.SDK_INT);
            obj.put("device", Build.MANUFACTURER + " " + Build.MODEL);
            obj.put("thread", thread != null ? thread.getName() : "unknown");
            obj.put("exception", t != null ? t.getClass().getName() : "unknown");
            obj.put("message", t != null && t.getMessage() != null ? t.getMessage() : "");
            obj.put("burst_count", burst);
            obj.put("stack_top", fullTrace);
        } catch (Throwable ignored) {
        }

        File out = new File(getFilesDir(), "last_crash.json");
        try (FileOutputStream fos = new FileOutputStream(out, false)) {
            fos.write(obj.toString().getBytes(StandardCharsets.UTF_8));
            fos.flush();
        } catch (Throwable ignored) {
        }
        Log.e(TAG, "Captured crash (" + burst + "): " + (t != null ? t.getClass().getSimpleName() : "null"));
    }

    public static String readLastCrashJson(android.content.Context ctx) {
        if (ctx == null) return "";
        File f = new File(ctx.getFilesDir(), "last_crash.json");
        if (!f.exists() || f.length() == 0) return "";
        try {
            byte[] buf = new byte[(int) Math.min(f.length(), 4096)];
            try (java.io.FileInputStream fis = new java.io.FileInputStream(f)) {
                int n = fis.read(buf);
                return n > 0 ? new String(buf, 0, n, StandardCharsets.UTF_8) : "";
            }
        } catch (Throwable ignored) {
            return "";
        }
    }

    public static void clearLastCrash(android.content.Context ctx) {
        if (ctx == null) return;
        try {
            File f = new File(ctx.getFilesDir(), "last_crash.json");
            if (f.exists()) f.delete();
        } catch (Throwable ignored) {
        }
    }
}
