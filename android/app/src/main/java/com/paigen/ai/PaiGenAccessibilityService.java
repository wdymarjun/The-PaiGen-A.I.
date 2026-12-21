package com.paigen.ai;

import android.accessibilityservice.AccessibilityService;
import android.accessibilityservice.GestureDescription;
import android.animation.Animator;
import android.animation.AnimatorListenerAdapter;
import android.animation.ValueAnimator;
import android.app.WallpaperManager;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ContentUris;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.util.DisplayMetrics;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;
import android.view.animation.DecelerateInterpolator;
import android.widget.LinearLayout;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.InputStream;
import java.net.URLEncoder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * PaiGen AI v7.5 Live Hover Screen-Analyzing Command Agent (Zero-Hallucination Engine).
 *
 * Key upgrades over v7.4:
 * 1. Real Live Hover Analyze Mode (replaces random idle bouncing!): shows monochrome floating
 *    HUD pill (`[LIVE] <pkg> · <N> controls`) with 1-tap `ASK` (voice/command over any app) and
 *    `STOP` — Privacy Shield apps show `[SHIELD]` and are NEVER cached, hovered, or indexed.
 * 2. Monochrome `TargetBoxOverlayView` reticle: draws crisp machined white corner brackets +
 *    label pill directly over the exact candidate node being inspected or locked onto.
 * 3. Native Closed-Loop `live_hover_command` workflow:
 *    Observe -> Parse Intent -> Score Visible Candidates -> Hover-Inspect Top 2-3 Nodes ->
 *    HITL Safety Gate -> Lock Reticle & Act -> Strict Post-Action UI-Hash Verify -> Honest Report.
 * 4. Retains all v7.4 verified cross-app pipelines (`pinterest_to_wallpaper`, `whatsapp_precision`,
 *    `linkedin_read_post`, `linkedin_comment_draft`, `gemini_image`, `social_message`).
 */
public class PaiGenAccessibilityService extends AccessibilityService {
    private static volatile PaiGenAccessibilityService sInstance = null;
    private static volatile String sLastWorkflowResult = "";
    private static volatile long sLastWorkflowResultTs = 0L;

    // Continuous passive UI cache (NON-SENSITIVE apps only!)
    private static volatile String sCachedPkg = "";
    private static volatile int sCachedUiHash = 0;
    private static volatile long sLastCacheMs = 0L;
    private static volatile List<String> sCachedTexts = new ArrayList<>();
    private static volatile List<String> sCachedButtons = new ArrayList<>();
    private final Map<String, JSONObject> skillGraphApps = new HashMap<>();

    private static final List<String> SENSITIVE_PKG_TOKENS = Arrays.asList(
        "paisa", "phonepe", "paytm", "bhim", "upi", "sbi", "hdfc", "icici", "axis",
        "kotak", "bobworld", "canara", "pnb", "cred", "bank", "bankofbaroda", "mconnect",
        "digilocker", "mirae", "gpay", "wallet",
        "1password", "bitwarden", "lastpass", "keepass", "dashlane", "authenticator",
        "authy", "totp"
    );

    private static final List<String> HIGH_RISK_TAP_TOKENS = Arrays.asList(
        "pay now", "send money", "confirm payment", "place order",
        "delete account", "factory reset", "uninstall", "transfer money",
        "send otp", "submit payment"
    );

    private static final List<String> CONFIRM_BEFORE_TAP_TOKENS = Arrays.asList(
        "send", "post", "publish", "delete", "remove", "pay", "checkout", "buy now"
    );

    private WindowManager wm;
    private HoverCursorView cursorView;
    private WindowManager.LayoutParams cursorParams;
    private TargetBoxOverlayView targetBoxView;
    private boolean targetBoxAttached = false;
    private LinearLayout hudPill;
    private TextView hudText;
    private WindowManager.LayoutParams hudParams;
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private volatile boolean cursorAttached = false;
    private volatile boolean hudAttached = false;
    private volatile boolean liveHoverMode = false;
    private final AtomicBoolean workflowCancel = new AtomicBoolean(false);
    private volatile boolean workflowRunning = false;
    private volatile float curX = 540f;
    private volatile float curY = 1200f;
    private int screenW = 1260;
    private int screenH = 2800;

    private final Runnable liveAnalyzeTick = new Runnable() {
        @Override
        public void run() {
            if (!liveHoverMode || sInstance == null) return;
            if (!workflowRunning) {
                try {
                    AccessibilityNodeInfo root = getRootInActiveWindow();
                    if (root != null) {
                        String pkg = safePkg(root);
                        if (isSensitivePackage(pkg)) {
                            root.recycle();
                            hideTargetBox();
                            showHud("[SHIELD] Protected app");
                        } else {
                            List<String> t = new ArrayList<>();
                            List<String> b = new ArrayList<>();
                            collectScreenContent(root, t, b, 22);
                            root.recycle();
                            sCachedPkg = pkg;
                            sCachedTexts = t;
                            sCachedButtons = b;
                            sCachedUiHash = (pkg + "|" + t.toString() + "|" + b.toString()).hashCode();
                            showHud("[LIVE] " + shortPkgName(pkg) + " \u00b7 " + b.size() + " btns");
                        }
                    }
                } catch (Exception ignored) {}
            }
            mainHandler.postDelayed(this, 650L);
        }
    };

    private static String shortPkgName(String pkg) {
        if (pkg == null || pkg.isEmpty()) return "screen";
        String low = pkg.toLowerCase(Locale.ROOT);
        if (low.contains("whatsapp")) return "WhatsApp";
        if (low.contains("linkedin")) return "LinkedIn";
        if (low.contains("pinterest")) return "Pinterest";
        if (low.contains("instagram")) return "Instagram";
        if (low.contains("youtube")) return "YouTube";
        if (low.contains("telegram")) return "Telegram";
        if (low.contains("chrome")) return "Chrome";
        if (low.contains("bard") || low.contains("gemini")) return "Gemini";
        if (low.contains("chatgpt")) return "ChatGPT";
        if (low.contains("gallery")) return "Gallery";
        if (low.contains("paigen")) return "PaiGen";
        if (low.contains("launcher")) return "Home";
        int dot = pkg.lastIndexOf('.');
        String tail = dot >= 0 && dot + 1 < pkg.length() ? pkg.substring(dot + 1) : pkg;
        return tail.length() > 14 ? tail.substring(0, 14) : tail;
    }

    public static PaiGenAccessibilityService getInstance() { return sInstance; }
    public static boolean isServiceEnabled() { return sInstance != null; }

    public static String consumeLastResult() {
        String r = sLastWorkflowResult;
        sLastWorkflowResult = "";
        return r == null ? "" : r;
    }

    public static String getCachedSnapshotSummary() {
        return "{\"pkg\":\"" + sCachedPkg + "\",\"hash\":" + sCachedUiHash + ",\"age_ms\":" + (System.currentTimeMillis() - sLastCacheMs) + "}";
    }

    @Override
    protected void onServiceConnected() {
        super.onServiceConnected();
        sInstance = this;
        wm = (WindowManager) getSystemService(Context.WINDOW_SERVICE);
        updateScreenMetrics();
        loadBundledSkillGraph();
        mainHandler.post(this::ensureCursorOverlay);
    }

    private void loadBundledSkillGraph() {
        new Thread(() -> {
            try (InputStream is = getAssets().open("phone_skill_graph.json")) {
                byte[] buf = new byte[is.available()];
                int n = is.read(buf);
                if (n <= 0) return;
                JSONObject root = new JSONObject(new String(buf, 0, n, "UTF-8"));
                JSONObject apps = root.optJSONObject("apps");
                if (apps != null) {
                    JSONArray names = apps.names();
                    if (names != null) {
                        for (int i = 0; i < names.length(); i++) {
                            String id = names.getString(i);
                            JSONObject meta = apps.optJSONObject(id);
                            if (meta != null) {
                                String pkg = meta.optString("package", "");
                                if (!pkg.isEmpty() && !isSensitivePackage(pkg)) {
                                    skillGraphApps.put(pkg, meta);
                                }
                            }
                        }
                    }
                }
            } catch (Exception ignored) {}
        }, "paigen-skill-graph-load").start();
    }

    @Override
    public void onAccessibilityEvent(AccessibilityEvent event) {
        if (event == null) return;
        long now = System.currentTimeMillis();
        if (now - sLastCacheMs < 350L) return; // Throttled zero-lag caching
        CharSequence pkgCs = event.getPackageName();
        String pkg = pkgCs != null ? pkgCs.toString() : "";
        if (pkg.isEmpty() || isSensitivePackage(pkg)) return; // NEVER cache sensitive apps
        sLastCacheMs = now;
        try {
            AccessibilityNodeInfo root = getRootInActiveWindow();
            if (root == null) return;
            String activePkg = safePkg(root);
            if (isSensitivePackage(activePkg)) { root.recycle(); return; }
            List<String> texts = new ArrayList<>();
            List<String> buttons = new ArrayList<>();
            collectScreenContent(root, texts, buttons, 22);
            root.recycle();
            sCachedPkg = activePkg;
            sCachedTexts = texts;
            sCachedButtons = buttons;
            sCachedUiHash = (activePkg + "|" + texts.toString() + "|" + buttons.toString()).hashCode();
        } catch (Exception ignored) {}
    }

    @Override
    public void onInterrupt() {
        stopWorkflow();
        setAmbientHover(false);
    }

    @Override
    public void onDestroy() {
        stopWorkflow();
        setAmbientHover(false);
        removeTargetBoxOverlay();
        removeCursorOverlay();
        hideHud();
        sInstance = null;
        super.onDestroy();
    }

    private void updateScreenMetrics() {
        try {
            DisplayMetrics dm = getResources().getDisplayMetrics();
            if (dm.widthPixels > 100 && dm.heightPixels > 100) {
                screenW = dm.widthPixels;
                screenH = dm.heightPixels;
                curX = screenW * 0.5f;
                curY = screenH * 0.5f;
            }
        } catch (Exception ignored) {}
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private int currentUiHash() {
        try {
            AccessibilityNodeInfo root = getRootInActiveWindow();
            if (root == null) return 0;
            String pkg = safePkg(root);
            if (isSensitivePackage(pkg)) { root.recycle(); return -1; }
            List<String> t = new ArrayList<>();
            List<String> b = new ArrayList<>();
            collectScreenContent(root, t, b, 16);
            root.recycle();
            return (pkg + "|" + t.toString() + "|" + b.toString()).hashCode();
        } catch (Exception e) {
            return 0;
        }
    }

    private boolean waitForUiChange(int beforeHash, long timeoutMs) {
        long deadline = System.currentTimeMillis() + timeoutMs;
        while (System.currentTimeMillis() < deadline && !workflowCancel.get()) {
            int now = currentUiHash();
            if (now != 0 && now != beforeHash) return true;
            sleepMs(220L);
        }
        return false;
    }

    private boolean waitForPackage(String targetPkg, long timeoutMs) {
        long deadline = System.currentTimeMillis() + timeoutMs;
        while (System.currentTimeMillis() < deadline && !workflowCancel.get()) {
            try {
                AccessibilityNodeInfo root = getRootInActiveWindow();
                if (root != null) {
                    String p = safePkg(root);
                    root.recycle();
                    if (p.equals(targetPkg)) return true;
                }
            } catch (Exception ignored) {}
            sleepMs(220L);
        }
        return false;
    }

    // ── Monochrome OLED Floating Cursor & Live Step HUD ──────────────────────
    private void ensureCursorOverlay() {
        if (cursorAttached || wm == null) return;
        try {
            int sizePx = dp(42);
            cursorView = new HoverCursorView(this);
            cursorParams = new WindowManager.LayoutParams(
                sizePx, sizePx,
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.LOLLIPOP_MR1
                    ? WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY
                    : WindowManager.LayoutParams.TYPE_SYSTEM_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                    | WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                    | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
                    | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                PixelFormat.TRANSLUCENT
            );
            cursorParams.gravity = Gravity.TOP | Gravity.START;
            cursorParams.x = (int) curX - sizePx / 2;
            cursorParams.y = (int) curY - sizePx / 2;
            wm.addView(cursorView, cursorParams);
            cursorView.setVisibility(View.INVISIBLE);
            cursorAttached = true;
        } catch (Exception ignored) {}
    }

    private void ensureTargetBoxOverlay() {
        if (targetBoxAttached || wm == null) return;
        try {
            targetBoxView = new TargetBoxOverlayView(this);
            WindowManager.LayoutParams lp = new WindowManager.LayoutParams(
                WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.MATCH_PARENT,
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.LOLLIPOP_MR1
                    ? WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY
                    : WindowManager.LayoutParams.TYPE_SYSTEM_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                    | WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                    | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
                    | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                PixelFormat.TRANSLUCENT
            );
            lp.gravity = Gravity.TOP | Gravity.START;
            wm.addView(targetBoxView, lp);
            targetBoxAttached = true;
        } catch (Exception ignored) {}
    }

    private void showTargetBox(Rect rect, String label, boolean locked) {
        if (rect == null || rect.isEmpty()) return;
        final Rect copy = new Rect(rect);
        final String lbl = label == null ? "" : (label.length() > 30 ? label.substring(0, 30) : label);
        mainHandler.post(() -> {
            ensureTargetBoxOverlay();
            if (targetBoxView != null) {
                targetBoxView.setTarget(copy, lbl, locked);
            }
        });
    }

    private void hideTargetBox() {
        mainHandler.post(() -> {
            if (targetBoxView != null) targetBoxView.clearTarget();
        });
    }

    private void removeTargetBoxOverlay() {
        mainHandler.post(() -> {
            if (targetBoxAttached && wm != null && targetBoxView != null) {
                try { wm.removeView(targetBoxView); } catch (Exception ignored) {}
            }
            targetBoxAttached = false;
            targetBoxView = null;
        });
    }

    private void removeCursorOverlay() {
        mainHandler.post(() -> {
            if (cursorAttached && wm != null && cursorView != null) {
                try { wm.removeView(cursorView); } catch (Exception ignored) {}
            }
            cursorAttached = false;
            cursorView = null;
        });
    }

    private void launchVoiceAskOverlay() {
        try {
            Intent i = new Intent(this, MainActivity.class);
            i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_SINGLE_TOP);
            i.putExtra("action", "paigen_voice_ask");
            startActivity(i);
        } catch (Exception ignored) {}
    }

    private void showHud(String text) {
        mainHandler.post(() -> {
            if (wm == null) return;
            if (!hudAttached) {
                try {
                    hudPill = new LinearLayout(this);
                    hudPill.setOrientation(LinearLayout.HORIZONTAL);
                    hudPill.setGravity(Gravity.CENTER_VERTICAL);
                    hudPill.setPadding(dp(14), dp(8), dp(8), dp(8));
                    GradientDrawable bg = new GradientDrawable();
                    bg.setColor(Color.argb(244, 4, 4, 4));
                    bg.setCornerRadius(dp(24));
                    bg.setStroke(dp(1), Color.argb(180, 255, 255, 255));
                    hudPill.setBackground(bg);

                    hudText = new TextView(this);
                    hudText.setTextColor(Color.WHITE);
                    hudText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
                    hudText.setMaxWidth(dp(210));
                    hudText.setSingleLine(true);
                    hudPill.addView(hudText);

                    TextView askBtn = new TextView(this);
                    askBtn.setText("ASK");
                    askBtn.setTextColor(Color.WHITE);
                    askBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
                    askBtn.setPadding(dp(9), dp(4), dp(9), dp(4));
                    GradientDrawable abg = new GradientDrawable();
                    abg.setColor(Color.argb(255, 28, 28, 28));
                    abg.setCornerRadius(dp(14));
                    abg.setStroke(dp(1), Color.argb(140, 255, 255, 255));
                    askBtn.setBackground(abg);
                    LinearLayout.LayoutParams alp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.WRAP_CONTENT,
                        LinearLayout.LayoutParams.WRAP_CONTENT
                    );
                    alp.leftMargin = dp(8);
                    askBtn.setLayoutParams(alp);
                    askBtn.setOnClickListener(v -> launchVoiceAskOverlay());
                    hudPill.addView(askBtn);

                    TextView stopBtn = new TextView(this);
                    stopBtn.setText("STOP");
                    stopBtn.setTextColor(Color.BLACK);
                    stopBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
                    stopBtn.setPadding(dp(9), dp(4), dp(9), dp(4));
                    GradientDrawable sbg = new GradientDrawable();
                    sbg.setColor(Color.WHITE);
                    sbg.setCornerRadius(dp(14));
                    stopBtn.setBackground(sbg);
                    LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.WRAP_CONTENT,
                        LinearLayout.LayoutParams.WRAP_CONTENT
                    );
                    lp.leftMargin = dp(6);
                    stopBtn.setLayoutParams(lp);
                    stopBtn.setOnClickListener(v -> {
                        liveHoverMode = false;
                        mainHandler.removeCallbacks(liveAnalyzeTick);
                        stopWorkflow();
                    });
                    hudPill.addView(stopBtn);

                    hudParams = new WindowManager.LayoutParams(
                        WindowManager.LayoutParams.WRAP_CONTENT,
                        WindowManager.LayoutParams.WRAP_CONTENT,
                        Build.VERSION.SDK_INT >= Build.VERSION_CODES.LOLLIPOP_MR1
                            ? WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY
                            : WindowManager.LayoutParams.TYPE_SYSTEM_OVERLAY,
                        WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                            | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                        PixelFormat.TRANSLUCENT
                    );
                    hudParams.gravity = Gravity.TOP | Gravity.CENTER_HORIZONTAL;
                    hudParams.y = dp(44);
                    wm.addView(hudPill, hudParams);
                    hudAttached = true;
                } catch (Exception ignored) {
                    return;
                }
            }
            if (hudText != null) hudText.setText(text);
            if (hudPill != null) hudPill.setVisibility(View.VISIBLE);
        });
    }

    private void hideHud() {
        mainHandler.post(() -> {
            if (hudAttached && wm != null && hudPill != null) {
                try { wm.removeView(hudPill); } catch (Exception ignored) {}
            }
            hudAttached = false;
            hudPill = null;
            hudText = null;
        });
    }

    private void glideCursorTo(float targetX, float targetY, long durationMs, Runnable onArrived) {
        mainHandler.post(() -> {
            ensureCursorOverlay();
            if (!cursorAttached || cursorView == null || cursorParams == null) {
                if (onArrived != null) onArrived.run();
                return;
            }
            cursorView.setVisibility(View.VISIBLE);
            final float startX = curX;
            final float startY = curY;
            final int half = cursorParams.width / 2;
            final float clampedX = Math.max(half, Math.min(screenW - half, targetX));
            final float clampedY = Math.max(half, Math.min(screenH - half, targetY));

            ValueAnimator anim = ValueAnimator.ofFloat(0f, 1f);
            anim.setDuration(Math.max(110L, durationMs));
            anim.setInterpolator(new DecelerateInterpolator());
            anim.addUpdateListener(a -> {
                float t = (float) a.getAnimatedValue();
                float arc = (float) (Math.sin(t * Math.PI) * 22f);
                curX = startX + (clampedX - startX) * t + arc;
                curY = startY + (clampedY - startY) * t;
                cursorParams.x = (int) curX - half;
                cursorParams.y = (int) curY - half;
                try { wm.updateViewLayout(cursorView, cursorParams); } catch (Exception ignored) {}
            });
            anim.addListener(new AnimatorListenerAdapter() {
                @Override
                public void onAnimationEnd(Animator animation) {
                    cursorView.pulse();
                    if (onArrived != null) onArrived.run();
                    if (!workflowRunning) {
                        mainHandler.postDelayed(() -> {
                            if (!workflowRunning && cursorView != null) {
                                cursorView.setVisibility(View.INVISIBLE);
                            }
                        }, 800L);
                    }
                }
            });
            anim.start();
        });
    }

    public String setAmbientHover(boolean enable) {
        liveHoverMode = enable;
        mainHandler.removeCallbacks(liveAnalyzeTick);
        if (enable) {
            updateScreenMetrics();
            mainHandler.post(() -> {
                ensureCursorOverlay();
                ensureTargetBoxOverlay();
            });
            showHud("[LIVE] Analyzing screen...");
            mainHandler.postDelayed(liveAnalyzeTick, 180L);
            return "{\"ok\":true,\"message\":\"Live Hover Analyze Mode is ON. Zero random bouncing — I am reading the active screen now. Tap ASK on the top pill to give a command over any app.\"}";
        }
        hideTargetBox();
        mainHandler.post(() -> {
            if (cursorView != null) cursorView.setVisibility(View.INVISIBLE);
            if (!workflowRunning) hideHud();
        });
        return "{\"ok\":true,\"message\":\"Live Hover Analyze Mode stopped.\"}";
    }

    // ── Native Verified Cross-App Workflow Runner ─────────────────────────────
    public void stopWorkflow() {
        workflowCancel.set(true);
        workflowRunning = false;
        hideTargetBox();
        mainHandler.post(() -> {
            if (cursorView != null) cursorView.setVisibility(View.INVISIBLE);
        });
        if (!liveHoverMode) {
            mainHandler.postDelayed(this::hideHud, 180L);
        }
    }

    public String startWorkflowJson(String jsonSpec) {
        try {
            JSONObject spec = new JSONObject(jsonSpec);
            String type = spec.optString("type", "").trim().toLowerCase(Locale.ROOT);
            if (type.isEmpty()) return "{\"ok\":false,\"message\":\"Missing workflow type.\"}";
            workflowCancel.set(false);
            workflowRunning = true;
            updateScreenMetrics();

            new Thread(() -> {
                try {
                    if ("live_hover_command".equals(type)) {
                        runLiveHoverCommand(spec.optString("command", ""));
                    } else if ("pinterest_to_wallpaper".equals(type)) {
                        runPinterestToWallpaper(spec.optString("topic", ""));
                    } else if ("whatsapp_precision".equals(type)) {
                        runWhatsAppPrecision(spec.optString("recipient", ""), spec.optString("message", ""));
                    } else if ("linkedin_read_post".equals(type)) {
                        runLinkedInPostWorkflow(spec.optString("person", ""), false, "");
                    } else if ("linkedin_comment_draft".equals(type)) {
                        runLinkedInPostWorkflow(spec.optString("person", ""), true, spec.optString("comment", ""));
                    } else if ("gemini_image".equals(type)) {
                        runGeminiImageWorkflow(spec.optString("prompt", ""));
                    } else if ("social_message".equals(type)) {
                        String plat = spec.optString("platform", "whatsapp");
                        if (plat.toLowerCase(Locale.ROOT).contains("whatsapp")) {
                            runWhatsAppPrecision(spec.optString("recipient", ""), spec.optString("message", ""));
                        } else {
                            runSocialMessageWorkflow(plat, spec.optString("recipient", ""), spec.optString("message", ""));
                        }
                    } else {
                        runLiveHoverCommand(type + " " + spec.optString("command", ""));
                    }
                } catch (Exception e) {
                    String err = "Workflow stopped: " + e.getMessage();
                    showHud(err);
                    sLastWorkflowResult = err;
                } finally {
                    workflowRunning = false;
                    mainHandler.postDelayed(() -> {
                        hideTargetBox();
                        if (cursorView != null) cursorView.setVisibility(View.INVISIBLE);
                        if (!liveHoverMode) hideHud();
                    }, 3600L);
                }
            }, "paigen-verified-op").start();

            return "{\"ok\":true,\"message\":\"Live hover command started (" + type + "). Watch the white corner-reticle and HUD pill on your screen.\"}";
        } catch (Exception e) {
            return "{\"ok\":false,\"message\":\"Invalid workflow spec.\"}";
        }
    }

    private void sleepMs(long ms) {
        long end = System.currentTimeMillis() + ms;
        while (System.currentTimeMillis() < end && !workflowCancel.get()) {
            try { Thread.sleep(Math.min(100L, end - System.currentTimeMillis())); } catch (InterruptedException ignored) { break; }
        }
    }

    private boolean launchUriOrPkg(String uriStr, String pkg) {
        try {
            if (uriStr != null && !uriStr.isEmpty()) {
                Intent i = new Intent(Intent.ACTION_VIEW, Uri.parse(uriStr));
                i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                if (pkg != null && !pkg.isEmpty()) i.setPackage(pkg);
                try {
                    startActivity(i);
                    return true;
                } catch (Exception ignored) {
                    startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(uriStr)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                    return true;
                }
            }
            if (pkg != null && !pkg.isEmpty()) {
                Intent li = getPackageManager().getLaunchIntentForPackage(pkg);
                if (li != null) {
                    li.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    startActivity(li);
                    return true;
                }
            }
        } catch (Exception ignored) {}
        return false;
    }

    private String resolvePackage(String app) {
        String a = (app == null ? "" : app.trim().toLowerCase(Locale.ROOT));
        if (a.contains("whatsapp")) return "com.whatsapp";
        if (a.contains("linkedin")) return "com.linkedin.android";
        if (a.contains("instagram") || a.equals("ig")) return "com.instagram.android";
        if (a.contains("pinterest")) return "com.pinterest";
        if (a.contains("gallery") || a.contains("album")) return "com.vivo.gallery";
        if (a.contains("gemini") || a.contains("bard")) return "com.google.android.apps.bard";
        if (a.contains("chatgpt")) return "com.openai.chatgpt";
        if (a.contains("telegram")) return "org.telegram.messenger";
        if (a.contains("discord")) return "com.discord";
        if (a.contains("messenger")) return "com.facebook.orca";
        if (a.contains("reddit")) return "com.reddit.frontpage";
        if (a.contains("youtube")) return "com.google.android.youtube";
        return "";
    }

    private boolean tapNodeByResIdOrText(String resId, String label, boolean verifyChange, long timeoutMs) {
        if (workflowCancel.get()) return false;
        long deadline = System.currentTimeMillis() + timeoutMs;
        int beforeHash = verifyChange ? currentUiHash() : 0;
        String low = label == null ? "" : label.trim().toLowerCase(Locale.ROOT);

        while (System.currentTimeMillis() < deadline && !workflowCancel.get()) {
            try {
                AccessibilityNodeInfo root = getRootInActiveWindow();
                if (root != null && !isSensitivePackage(safePkg(root))) {
                    AccessibilityNodeInfo hit = null;
                    String matchedLabel = label;

                    // 1. Deterministic resource-ID lookup first (fastest & most accurate!)
                    if (resId != null && !resId.isEmpty()) {
                        List<AccessibilityNodeInfo> byId = root.findAccessibilityNodeInfosByViewId(resId);
                        if (byId != null && !byId.isEmpty()) {
                            hit = byId.get(0);
                            if (hit.getText() != null) matchedLabel = hit.getText().toString();
                        }
                    }

                    // 2. Fuzzy text / contentDescription fallback
                    if (hit == null && !low.isEmpty()) {
                        BestNode scored = new BestNode();
                        findBestMatchingNode(root, low, low.split("\\s+"), scored);
                        if (scored.node != null && scored.score >= 30) {
                            hit = scored.node;
                            matchedLabel = scored.label;
                        }
                    }

                    if (hit != null) {
                        if (isBlockedTapLabel(matchedLabel)) {
                            root.recycle();
                            return false;
                        }
                        Rect b = new Rect();
                        hit.getBoundsInScreen(b);
                        final AccessibilityNodeInfo target = AccessibilityNodeInfo.obtain(hit);
                        final float tx = b.exactCenterX();
                        final float ty = b.exactCenterY();
                        root.recycle();

                        CountDownLatch latch = new CountDownLatch(1);
                        showTargetBox(b, matchedLabel, true);
                        glideCursorTo(tx, ty, 300L, () -> {
                            try {
                                if (!dispatchTapGesture(tx, ty)) {
                                    AccessibilityNodeInfo anc = findClickableAncestor(target);
                                    if (anc != null) anc.performAction(AccessibilityNodeInfo.ACTION_CLICK);
                                }
                            } catch (Exception ignored) {
                            } finally {
                                try { target.recycle(); } catch (Exception ignored) {}
                                latch.countDown();
                            }
                        });
                        latch.await(1300L, TimeUnit.MILLISECONDS);
                        mainHandler.postDelayed(this::hideTargetBox, 450L);

                        if (!verifyChange) return true;
                        if (waitForUiChange(beforeHash, 1400L)) return true;
                        // Fallback: retry via ACTION_CLICK directly if gesture didn't change screen
                        try {
                            AccessibilityNodeInfo r2 = getRootInActiveWindow();
                            if (r2 != null) {
                                BestNode retry = new BestNode();
                                if (!low.isEmpty()) findBestMatchingNode(r2, low, low.split("\\s+"), retry);
                                if (retry.node != null) {
                                    AccessibilityNodeInfo anc = findClickableAncestor(retry.node);
                                    if (anc != null) anc.performAction(AccessibilityNodeInfo.ACTION_CLICK);
                                }
                                r2.recycle();
                            }
                        } catch (Exception ignored) {}
                        return waitForUiChange(beforeHash, 1200L);
                    }
                    root.recycle();
                }
            } catch (Exception ignored) {}
            sleepMs(300L);
        }
        return false;
    }

    private boolean tapNodeBlocking(String needle, long timeoutMs) {
        return tapNodeByResIdOrText(null, needle, false, timeoutMs);
    }

    private boolean typeIntoResIdOrBest(String resId, String text, boolean submitIme) {
        if (workflowCancel.get() || text == null || text.isEmpty()) return false;
        try {
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("PaiGen", text));

            AccessibilityNodeInfo root = getRootInActiveWindow();
            if (root == null || isSensitivePackage(safePkg(root))) {
                if (root != null) root.recycle();
                return false;
            }
            AccessibilityNodeInfo target = null;
            if (resId != null && !resId.isEmpty()) {
                List<AccessibilityNodeInfo> byId = root.findAccessibilityNodeInfosByViewId(resId);
                if (byId != null && !byId.isEmpty()) target = byId.get(0);
            }
            if (target == null) target = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
            if (target == null) target = findFirstEditable(root);
            if (target == null || target.isPassword()) {
                root.recycle();
                return false;
            }
            Rect b = new Rect();
            target.getBoundsInScreen(b);
            final AccessibilityNodeInfo inp = AccessibilityNodeInfo.obtain(target);
            root.recycle();

            final AtomicBoolean okRef = new AtomicBoolean(false);
            CountDownLatch latch = new CountDownLatch(1);
            showTargetBox(b, "INPUT", true);
            glideCursorTo(b.exactCenterX(), b.exactCenterY(), 260L, () -> {
                try {
                    inp.performAction(AccessibilityNodeInfo.ACTION_CLICK);
                    inp.performAction(AccessibilityNodeInfo.ACTION_FOCUS);
                    Bundle args = new Bundle();
                    args.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text);
                    boolean setOk = inp.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args);
                    if (!setOk) {
                        setOk = inp.performAction(AccessibilityNodeInfo.ACTION_PASTE);
                    }
                    okRef.set(setOk);
                    if (submitIme && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                        inp.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.getId());
                    }
                } catch (Exception ignored) {
                } finally {
                    try { inp.recycle(); } catch (Exception ignored) {}
                    latch.countDown();
                }
            });
            latch.await(1600L, TimeUnit.MILLISECONDS);
            return okRef.get();
        } catch (Exception e) {
            return false;
        }
    }

    private boolean typeIntoBestInputBlocking(String text, boolean submitIme) {
        return typeIntoResIdOrBest(null, text, submitIme);
    }

    private void scrollBlocking(String dir) {
        CountDownLatch latch = new CountDownLatch(1);
        scrollInternal(dir, latch::countDown);
        try { latch.await(1500L, TimeUnit.MILLISECONDS); } catch (InterruptedException ignored) {}
    }

    private void deliverResultToApp(String summary) {
        sLastWorkflowResult = summary;
        sLastWorkflowResultTs = System.currentTimeMillis();
        try {
            Intent back = new Intent(this, MainActivity.class);
            back.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_SINGLE_TOP);
            back.putExtra("action", "paigen_operator_result");
            back.putExtra("operator_result", summary);
            startActivity(back);
        } catch (Exception ignored) {}
    }

    // ── PRIORITY WORKFLOW 0: Real Live Hover Screen-Analyzing Command Agent ───
    private static class CandidateNode {
        final Rect bounds;
        final String label;
        final String viewId;
        final int score;
        final boolean clickable;
        final boolean editable;

        CandidateNode(Rect bounds, String label, String viewId, int score, boolean clickable, boolean editable) {
            this.bounds = new Rect(bounds);
            this.label = label;
            this.viewId = viewId == null ? "" : viewId;
            this.score = score;
            this.clickable = clickable;
            this.editable = editable;
        }
    }

    private static boolean requiresConfirmBeforeTap(String label) {
        String low = (label == null ? "" : label).trim().toLowerCase(Locale.ROOT);
        for (String tok : CONFIRM_BEFORE_TAP_TOKENS) {
            if (low.equals(tok) || low.startsWith(tok + " ") || low.endsWith(" " + tok)) {
                return true;
            }
        }
        return false;
    }

    private void collectScoredCandidates(
            AccessibilityNodeInfo node,
            String needle,
            String[] tokens,
            boolean inspectMode,
            List<CandidateNode> out,
            int maxScan
    ) {
        if (node == null || out.size() >= maxScan) return;
        if (node.isVisibleToUser() && !node.isPassword()) {
            String rawT = node.getText() != null ? node.getText().toString().trim() : "";
            String rawD = node.getContentDescription() != null ? node.getContentDescription().toString().trim() : "";
            String chosen = !rawT.isEmpty() ? rawT : rawD;
            String viewId = node.getViewIdResourceName() != null ? node.getViewIdResourceName() : "";
            Rect r = new Rect();
            node.getBoundsInScreen(r);
            boolean validBounds = r.width() >= 28 && r.height() >= 28
                && r.right > 0 && r.bottom > 0 && r.left < screenW && r.top < screenH;

            if (validBounds && !chosen.isEmpty() && chosen.length() <= 90) {
                int score = 0;
                if (inspectMode) {
                    if (node.isClickable()) score += 45;
                    if (node.isEditable()) score += 35;
                    if (chosen.length() <= 32) score += 15;
                    if (r.top > screenH * 0.06f && r.bottom < screenH * 0.94f) score += 10;
                } else {
                    String t = rawT.toLowerCase(Locale.ROOT);
                    String d = rawD.toLowerCase(Locale.ROOT);
                    String idLow = viewId.toLowerCase(Locale.ROOT);
                    if (t.equals(needle) || d.equals(needle)) score = 120;
                    else if (t.startsWith(needle) || d.startsWith(needle)) score = 90;
                    else if (t.contains(needle) || d.contains(needle)) score = 68;
                    else if (!needle.isEmpty() && idLow.contains(needle.replace(" ", "_"))) score = 58;
                    else if (tokens.length > 0) {
                        int hits = 0;
                        String combo = t + " " + d + " " + idLow;
                        for (String tok : tokens) {
                            if (tok.length() >= 2 && combo.contains(tok)) hits++;
                        }
                        if (hits > 0) score = hits * 24;
                    }
                    if (score > 0) {
                        if (node.isClickable()) score += 20;
                        if (node.isEditable()) score += 14;
                        if (chosen.length() <= 36) score += 6;
                    }
                }
                if (score > 0) {
                    boolean dup = false;
                    for (CandidateNode ex : out) {
                        if (Math.abs(ex.bounds.centerX() - r.centerX()) < 24
                                && Math.abs(ex.bounds.centerY() - r.centerY()) < 24) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        out.add(new CandidateNode(r, chosen, viewId, score, node.isClickable(), node.isEditable()));
                    }
                }
            }
        }
        for (int i = 0; i < node.getChildCount() && out.size() < maxScan; i++) {
            AccessibilityNodeInfo ch = node.getChild(i);
            if (ch != null) {
                collectScoredCandidates(ch, needle, tokens, inspectMode, out, maxScan);
                ch.recycle();
            }
        }
    }

    private void hoverInspectCandidate(CandidateNode c, String hudMsg, boolean locked, long holdMs) {
        if (workflowCancel.get() || c == null) return;
        showHud(hudMsg);
        showTargetBox(c.bounds, (locked ? "LOCK: " : "") + c.label + " \u00b7 " + c.score, locked);
        CountDownLatch latch = new CountDownLatch(1);
        glideCursorTo(c.bounds.exactCenterX(), c.bounds.exactCenterY(), locked ? 260L : 290L, latch::countDown);
        try { latch.await(900L, TimeUnit.MILLISECONDS); } catch (InterruptedException ignored) {}
        if (holdMs > 0) sleepMs(holdMs);
    }

    private void runLiveHoverCommand(String rawCommand) {
        String cmd = rawCommand == null ? "" : rawCommand.trim();
        if (cmd.isEmpty()) {
            showHud("Empty command.");
            sLastWorkflowResult = "Please give a command to run on screen, sir.";
            return;
        }
        String low = cmd.toLowerCase(Locale.ROOT);
        showHud("[SCAN] Reading screen...");

        // Handle "open <app> and/then <sub-action>" cleanly in one live loop
        String followUp = cmd;
        if (low.startsWith("open ") || low.startsWith("launch ")) {
            int splitIdx = low.indexOf(" and ");
            if (splitIdx < 0) splitIdx = low.indexOf(" then ");
            if (splitIdx > 5) {
                String appPart = cmd.substring(low.startsWith("open ") ? 5 : 7, splitIdx).trim();
                followUp = cmd.substring(splitIdx + (low.indexOf(" and ") == splitIdx ? 5 : 6)).trim();
                String pkg = resolvePackage(appPart);
                showHud("[1/3] Opening " + appPart + "...");
                if (!pkg.isEmpty()) {
                    launchUriOrPkg("", pkg);
                    waitForPackage(pkg, 4500L);
                    sleepMs(1400L);
                }
                if (workflowCancel.get()) return;
                low = followUp.toLowerCase(Locale.ROOT);
            }
        }

        // Global navigation commands
        if (low.matches("^(?:go\\s+)?(back|home|recents|recent\\s+apps|notifications|quick\\s+settings)$")) {
            String nav = low.replace("go ", "").trim();
            showHud("[ACT] " + nav);
            navigateGlobal(nav);
            sLastWorkflowResult = "Performed global navigation: " + nav + ".";
            return;
        }

        // Scroll commands
        if (low.matches("^(?:hover\\s+and\\s+)?(?:scroll|swipe)\\s+(up|down|left|right).*$")) {
            String dir = low.contains("up") ? "up" : low.contains("left") ? "left" : low.contains("right") ? "right" : "down";
            showHud("[ACT] Scrolling " + dir + "...");
            int bh = currentUiHash();
            scrollBlocking(dir);
            boolean changed = waitForUiChange(bh, 1300L);
            sLastWorkflowResult = changed
                ? ("Scrolled " + dir + " (screen content updated).")
                : ("Dispatched scroll " + dir + ", but visible content reached an edge or did not change.");
            showHud(sLastWorkflowResult);
            return;
        }

        // Privacy Shield check before touching/reading the active window
        AccessibilityNodeInfo root = null;
        String activePkg = "";
        try {
            root = getRootInActiveWindow();
            if (root == null) {
                sLastWorkflowResult = "No accessible screen is active right now.";
                showHud(sLastWorkflowResult);
                return;
            }
            activePkg = safePkg(root);
            if (isSensitivePackage(activePkg)) {
                root.recycle();
                sLastWorkflowResult = "Privacy Shield blocked inspecting or acting on protected app (" + activePkg + ").";
                showHud("[SHIELD] Blocked");
                return;
            }

            // Explicit analyze / read / scan screen -> visually inspect top 3 interactive nodes & report
            if (low.matches("^(?:analyze|read|scan|inspect|explain)(?:\\s+(?:my|the|this))?\\s+screen.*$")) {
                List<CandidateNode> top = new ArrayList<>();
                collectScoredCandidates(root, "", new String[0], true, top, 24);
                List<String> texts = new ArrayList<>();
                List<String> buttons = new ArrayList<>();
                collectScreenContent(root, texts, buttons, 18);
                root.recycle();
                root = null;

                Collections.sort(top, (a, b) -> Integer.compare(b.score, a.score));
                int inspectCount = Math.min(3, top.size());
                for (int i = 0; i < inspectCount && !workflowCancel.get(); i++) {
                    CandidateNode c = top.get(i);
                    hoverInspectCandidate(c, "[SCAN " + (i + 1) + "/" + inspectCount + "] " + c.label, false, 360L);
                }
                hideTargetBox();
                StringBuilder sb = new StringBuilder("Analyzed ").append(shortPkgName(activePkg))
                    .append(" (").append(buttons.size()).append(" controls): ");
                for (int i = 0; i < Math.min(4, texts.size()); i++) {
                    if (i > 0) sb.append(" | ");
                    sb.append(texts.get(i));
                }
                if (!buttons.isEmpty()) {
                    sb.append(". Controls: ");
                    for (int i = 0; i < Math.min(5, buttons.size()); i++) {
                        if (i > 0) sb.append(", ");
                        sb.append("[").append(buttons.get(i)).append("]");
                    }
                }
                sLastWorkflowResult = sb.toString();
                showHud("[DONE] " + shortPkgName(activePkg) + " analyzed");
                sleepMs(600L);
                deliverResultToApp(sb.toString());
                return;
            }

            // Type command -> highlight input box with reticle & inject text safely
            if (low.matches("^(?:hover\\s+and\\s+)?(?:type|write|enter)\\s+.+$")) {
                root.recycle();
                root = null;
                String textToType = followUp.replaceFirst("(?i)^(?:hover\\s+and\\s+)?(?:type|write|enter)\\s+", "").trim();
                showHud("[LOCK] Finding input box...");
                boolean ok = typeIntoBestInputBlocking(textToType, false);
                sLastWorkflowResult = ok
                    ? ("Locked input box and typed '" + textToType + "' (paused before Submit/Send).")
                    : ("Could not find a non-password text field on " + shortPkgName(activePkg) + ".");
                showHud(ok ? "[DONE] Text injected" : "[MISS] No input box");
                return;
            }

            // Targeted hover -> inspect top candidates -> safety gate -> lock -> act -> verify
            String target = followUp
                .replaceFirst("(?i)^(?:hover(?:\\s+over)?|analyze\\s+(?:the\\s+)?screen\\s+and|scan\\s+(?:the\\s+)?screen\\s+and|find(?:\\s+and)?|look\\s+for(?:\\s+and)?)\\s+", "")
                .replaceFirst("(?i)^(?:and\\s+)?(?:tap|click|press|open|select|hit)\\s+", "")
                .replaceFirst("(?i)^(?:the\\s+|button\\s+|tab\\s+|icon\\s+)", "")
                .trim();
            if (target.isEmpty()) target = followUp.trim();
            String needle = target.toLowerCase(Locale.ROOT);
            String[] toks = needle.split("\\s+");

            List<CandidateNode> candidates = new ArrayList<>();
            collectScoredCandidates(root, needle, toks, false, candidates, 40);
            root.recycle();
            root = null;

            if (candidates.isEmpty()) {
                showHud("[MISS] '" + target + "' not on screen");
                sLastWorkflowResult = "Analyzed " + shortPkgName(activePkg) + ", but found no control matching '" + target + "'. Try scrolling or giving the exact button label.";
                return;
            }

            Collections.sort(candidates, (a, b) -> Integer.compare(b.score, a.score));
            int previewCount = Math.min(3, candidates.size());
            // Hover-inspect secondary candidates first so user sees real live analysis
            for (int i = previewCount - 1; i >= 1 && !workflowCancel.get(); i--) {
                CandidateNode c = candidates.get(i);
                hoverInspectCandidate(c, "[CHECK " + (previewCount - i) + "/" + previewCount + "] " + c.label, false, 240L);
            }
            if (workflowCancel.get()) return;

            CandidateNode best = candidates.get(0);
            if (isBlockedTapLabel(best.label)) {
                hoverInspectCandidate(best, "[BLOCKED] " + best.label, true, 700L);
                sLastWorkflowResult = "MuseSentinel hard-blocked tapping '" + best.label + "' for your safety.";
                return;
            }
            if (requiresConfirmBeforeTap(best.label) && !low.startsWith("confirm:")) {
                hoverInspectCandidate(best, "[CONFIRM] Tap " + best.label + " manually", true, 1400L);
                sLastWorkflowResult = "Locked onto '" + best.label + "' on " + shortPkgName(activePkg) + " and paused for your safety confirmation (I never auto-submit Send/Post/Pay/Delete).";
                return;
            }

            int beforeHash = currentUiHash();
            hoverInspectCandidate(best, "[LOCK] " + best.label, true, 180L);
            boolean tapped = dispatchTapGesture(best.bounds.exactCenterX(), best.bounds.exactCenterY());
            boolean changed = tapped && waitForUiChange(beforeHash, 1500L);
            if (!changed && !workflowCancel.get()) {
                // Deterministic fallback: ACTION_CLICK on clickable ancestor
                showHud("[RETRY] " + best.label);
                try {
                    AccessibilityNodeInfo r2 = getRootInActiveWindow();
                    if (r2 != null && !isSensitivePackage(safePkg(r2))) {
                        BestNode bn = new BestNode();
                        findBestMatchingNode(r2, best.label.toLowerCase(Locale.ROOT), best.label.toLowerCase(Locale.ROOT).split("\\s+"), bn);
                        if (bn.node != null) {
                            AccessibilityNodeInfo anc = findClickableAncestor(bn.node);
                            if (anc != null) anc.performAction(AccessibilityNodeInfo.ACTION_CLICK);
                        }
                        r2.recycle();
                    }
                } catch (Exception ignored) {}
                changed = waitForUiChange(beforeHash, 1200L);
            }

            if (changed) {
                showHud("[OK] " + best.label + " verified");
                sLastWorkflowResult = "Hovered, locked '" + best.label + "' (score " + best.score + ") on " + shortPkgName(activePkg) + ", tapped, and verified the screen changed.";
            } else {
                showHud("[WARN] Screen unchanged");
                sLastWorkflowResult = "Locked '" + best.label + "' (score " + best.score + ") on " + shortPkgName(activePkg) + " and tapped + retried ACTION_CLICK, but the screen hash did not change.";
            }
        } catch (Exception e) {
            sLastWorkflowResult = "Live hover command stopped: " + e.getMessage();
            showHud("[ERR] " + e.getMessage());
        } finally {
            if (root != null) {
                try { root.recycle(); } catch (Exception ignored) {}
            }
        }
    }

    // ── PRIORITY WORKFLOW 1: Pinterest -> Best Pin -> Download -> MediaStore -> Wallpaper ──
    private long queryLatestMediaIdAndTs(long[] outTs) {
        long latestId = -1L;
        long latestTs = 0L;
        Cursor cur = null;
        try {
            String[] proj = {MediaStore.Images.Media._ID, MediaStore.Images.Media.DATE_ADDED};
            cur = getContentResolver().query(
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI, proj, null, null,
                MediaStore.Images.Media.DATE_ADDED + " DESC"
            );
            if (cur != null && cur.moveToFirst()) {
                latestId = cur.getLong(0);
                latestTs = cur.getLong(1);
            }
        } catch (Exception ignored) {
        } finally {
            if (cur != null) cur.close();
        }
        outTs[0] = latestTs;
        return latestId;
    }

    private Uri pollNewDownloadedImage(long baselineId, long baselineTs, long timeoutMs, int[] outDims) {
        long deadline = System.currentTimeMillis() + timeoutMs;
        while (System.currentTimeMillis() < deadline && !workflowCancel.get()) {
            Cursor cur = null;
            try {
                String[] proj = {
                    MediaStore.Images.Media._ID,
                    MediaStore.Images.Media.DATE_ADDED,
                    MediaStore.Images.Media.WIDTH,
                    MediaStore.Images.Media.HEIGHT,
                    MediaStore.Images.Media.SIZE
                };
                cur = getContentResolver().query(
                    MediaStore.Images.Media.EXTERNAL_CONTENT_URI, proj, null, null,
                    MediaStore.Images.Media.DATE_ADDED + " DESC"
                );
                if (cur != null && cur.moveToFirst()) {
                    long id = cur.getLong(0);
                    long ts = cur.getLong(1);
                    int w = cur.getInt(2);
                    int h = cur.getInt(3);
                    long sz = cur.getLong(4);
                    if ((id != baselineId || ts > baselineTs) && sz > 10000L) {
                        outDims[0] = w;
                        outDims[1] = h;
                        return ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, id);
                    }
                }
            } catch (Exception ignored) {
            } finally {
                if (cur != null) cur.close();
            }
            sleepMs(700L);
        }
        return null;
    }

    private boolean tapLargestImageCard() {
        try {
            AccessibilityNodeInfo root = getRootInActiveWindow();
            if (root == null || isSensitivePackage(safePkg(root))) {
                if (root != null) root.recycle();
                return false;
            }
            Rect bestRect = null;
            long bestArea = 0L;
            List<Rect> candidates = new ArrayList<>();
            collectClickableBounds(root, candidates, 40);
            root.recycle();
            for (Rect r : candidates) {
                // Skip top search bar / bottom nav bar; prefer tall portrait wallpaper pins!
                if (r.top < screenH * 0.14f || r.bottom > screenH * 0.89f) continue;
                long area = (long) r.width() * (long) r.height();
                if (r.width() > screenW * 0.28f && r.height() > screenH * 0.16f && area > bestArea) {
                    bestArea = area;
                    bestRect = r;
                }
            }
            if (bestRect == null) return false;
            final float tx = bestRect.exactCenterX();
            final float ty = bestRect.exactCenterY();
            int beforeHash = currentUiHash();
            CountDownLatch latch = new CountDownLatch(1);
            showTargetBox(bestRect, "PIN", true);
            glideCursorTo(tx, ty, 340L, () -> {
                dispatchTapGesture(tx, ty);
                latch.countDown();
            });
            latch.await(1200L, TimeUnit.MILLISECONDS);
            mainHandler.postDelayed(this::hideTargetBox, 420L);
            return waitForUiChange(beforeHash, 2200L);
        } catch (Exception e) {
            return false;
        }
    }

    private void runPinterestToWallpaper(String topic) {
        String cleanTopic = (topic == null || topic.trim().isEmpty()) ? "minimalist black wallpaper" : topic.trim();
        long[] baseTs = new long[]{0L};
        long baseId = queryLatestMediaIdAndTs(baseTs);

        showHud("[1/6] Searching Pinterest: " + cleanTopic);
        String url = "https://www.pinterest.com/search/pins/?q=" + URLEncoder.encode(cleanTopic);
        if (!launchUriOrPkg(url, "com.pinterest")) {
            deliverResultToApp("Could not launch Pinterest (`com.pinterest`). Please verify it is installed.");
            return;
        }
        if (!waitForPackage("com.pinterest", 5000L)) {
            sleepMs(2000L);
        }
        sleepMs(2200L);
        if (workflowCancel.get()) return;

        showHud("[2/6] Selecting highest-res pin...");
        if (!tapLargestImageCard()) {
            scrollBlocking("down");
            sleepMs(900L);
            if (!tapLargestImageCard()) {
                deliverResultToApp("Opened Pinterest search for '" + cleanTopic + "', but could not verify opening a pin card. Please tap a photo and try again.");
                return;
            }
        }
        sleepMs(1400L);
        if (workflowCancel.get()) return;

        showHud("[3/6] Opening pin options...");
        boolean openedMore = tapNodeByResIdOrText(null, "More options", true, 2200L);
        if (!openedMore) openedMore = tapNodeByResIdOrText(null, "More", true, 1600L);
        if (!openedMore) openedMore = tapNodeByResIdOrText(null, "actions", true, 1200L);
        if (!openedMore) {
            // Last deterministic fallback: top-right overflow icon
            int bh = currentUiHash();
            dispatchTapGesture(screenW * 0.90f, screenH * 0.10f);
            waitForUiChange(bh, 1400L);
        }
        sleepMs(700L);
        if (workflowCancel.get()) return;

        showHud("[4/6] Downloading image...");
        boolean clickedDl = tapNodeByResIdOrText(null, "Download image", false, 2400L);
        if (!clickedDl) clickedDl = tapNodeByResIdOrText(null, "Download", false, 1600L);
        if (!clickedDl) {
            deliverResultToApp("Opened a Pinterest pin for '" + cleanTopic + "', but could not find the 'Download image' button (Pinterest UI may need one manual tap).");
            return;
        }

        showHud("[5/6] Waiting for download in Gallery...");
        int[] dims = new int[]{0, 0};
        Uri newImg = pollNewDownloadedImage(baseId, baseTs[0], 11000L, dims);
        if (newImg == null) {
            deliverResultToApp("Triggered Download on Pinterest for '" + cleanTopic + "', but no new image appeared in MediaStore within 11s. Check storage permission or tap Gallery.");
            return;
        }

        showHud("[6/6] Opening Wallpaper preview...");
        try {
            WallpaperManager wmSys = WallpaperManager.getInstance(this);
            Intent wpIntent = wmSys.getCropAndSetWallpaperIntent(newImg);
            wpIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
            startActivity(wpIntent);
            sLastWorkflowResult = "Downloaded Pinterest wallpaper for '" + cleanTopic + "' (" + dims[0] + "x" + dims[1] + ") and opened the system wallpaper preview. Tap Apply/Set Wallpaper to confirm.";
        } catch (Exception e) {
            // Fallback: open directly in vivo Gallery
            Intent g = new Intent(Intent.ACTION_VIEW);
            g.setDataAndType(newImg, "image/*");
            g.setPackage("com.vivo.gallery");
            g.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_GRANT_READ_URI_PERMISSION);
            try { startActivity(g); } catch (Exception ignored) {}
            sLastWorkflowResult = "Downloaded image (" + dims[0] + "x" + dims[1] + ") and opened Gallery. Tap More -> Set as wallpaper.";
        }
    }

    // ── PRIORITY WORKFLOW 2: WhatsApp Precision (Disambiguation + Verified Injection + HITL Send) ──
    private void runWhatsAppPrecision(String recipient, String message) {
        String rec = (recipient == null ? "" : recipient.trim());
        String msg = (message == null ? "" : message.trim());
        if (rec.isEmpty()) {
            deliverResultToApp("Which exact WhatsApp contact should I open, sir?");
            return;
        }

        showHud("[1/5] Opening WhatsApp...");
        if (!launchUriOrPkg("", "com.whatsapp")) {
            deliverResultToApp("Could not launch WhatsApp (`com.whatsapp`).");
            return;
        }
        waitForPackage("com.whatsapp", 4500L);
        sleepMs(1000L);
        if (workflowCancel.get()) return;

        showHud("[2/5] Searching " + rec + "...");
        boolean searchOk = tapNodeByResIdOrText("com.whatsapp:id/menuitem_search", "Search", true, 2400L);
        if (!searchOk) {
            deliverResultToApp("WhatsApp opened, but I could not verify the Search bar loaded. Please tap Search and try again.");
            return;
        }
        sleepMs(400L);
        if (!typeIntoBestInputBlocking(rec, true)) {
            deliverResultToApp("Opened WhatsApp Search, but could not type '" + rec + "'.");
            return;
        }
        sleepMs(1300L);
        if (workflowCancel.get()) return;

        // Disambiguation check: count distinct visible matching contact labels!
        List<String> matches = new ArrayList<>();
        try {
            AccessibilityNodeInfo root = getRootInActiveWindow();
            if (root != null) {
                List<String> t = new ArrayList<>(), b = new ArrayList<>();
                collectScreenContent(root, t, b, 24);
                root.recycle();
                String qLow = rec.toLowerCase(Locale.ROOT);
                for (String s : t) {
                    String sl = s.toLowerCase(Locale.ROOT);
                    if (sl.contains(qLow) && s.length() <= 45 && !matches.contains(s) && !sl.equals("search")) {
                        matches.add(s);
                    }
                }
            }
        } catch (Exception ignored) {}

        if (matches.size() >= 2 && !matches.get(0).equalsIgnoreCase(rec)) {
            StringBuilder sb = new StringBuilder("Multiple WhatsApp contacts match '").append(rec).append("': ");
            for (int i = 0; i < Math.min(4, matches.size()); i++) {
                if (i > 0) sb.append(", ");
                sb.append(matches.get(i));
            }
            sb.append(". Please specify the exact full name so I never message the wrong person.");
            deliverResultToApp(sb.toString());
            return;
        }

        showHud("[3/5] Opening chat with " + rec + "...");
        if (!tapNodeByResIdOrText(null, rec, true, 2600L)) {
            deliverResultToApp("Searched WhatsApp for '" + rec + "', but could not verify opening a matching chat.");
            return;
        }
        sleepMs(900L);
        if (workflowCancel.get()) return;

        if (!msg.isEmpty()) {
            showHud("[4/5] Injecting draft & verifying...");
            boolean typed = typeIntoResIdOrBest("com.whatsapp:id/entry", msg, false);
            if (!typed) {
                deliverResultToApp("Opened WhatsApp chat with '" + rec + "' and copied your draft, but could not verify text injection into the composer.");
                return;
            }
            sleepMs(500L);
            boolean sendVisible = hasNodeByResIdOrText("com.whatsapp:id/send", "Send");
            showHud(sendVisible ? "[5/5] Ready — verify & tap Send" : "Draft typed — verify chat");
            sLastWorkflowResult = "Verified WhatsApp draft inside chat with '" + rec + "'" + (sendVisible ? " with Send button ready." : ".") + " Please review and tap Send to confirm.";
        } else {
            showHud("[5/5] Chat open with " + rec);
            sLastWorkflowResult = "Opened WhatsApp chat with '" + rec + "'.";
        }
    }

    private boolean hasNodeByResIdOrText(String resId, String label) {
        try {
            AccessibilityNodeInfo root = getRootInActiveWindow();
            if (root == null) return false;
            boolean found = false;
            if (resId != null && !resId.isEmpty()) {
                List<AccessibilityNodeInfo> list = root.findAccessibilityNodeInfosByViewId(resId);
                found = list != null && !list.isEmpty();
            }
            if (!found && label != null && !label.isEmpty()) {
                BestNode bn = new BestNode();
                findBestMatchingNode(root, label.toLowerCase(Locale.ROOT), label.toLowerCase(Locale.ROOT).split("\\s+"), bn);
                found = bn.node != null && bn.score >= 50;
            }
            root.recycle();
            return found;
        } catch (Exception e) {
            return false;
        }
    }

    // ── LinkedIn & Gemini Verified Workflows ──────────────────────────────────
    private List<String> extractLongTexts(int maxItems) {
        List<String> out = new ArrayList<>();
        try {
            AccessibilityNodeInfo root = getRootInActiveWindow();
            if (root == null || isSensitivePackage(safePkg(root))) {
                if (root != null) root.recycle();
                return out;
            }
            collectLongTexts(root, out, maxItems);
            root.recycle();
        } catch (Exception ignored) {}
        return out;
    }

    private void collectLongTexts(AccessibilityNodeInfo node, List<String> out, int limit) {
        if (node == null || out.size() >= limit) return;
        if (node.isPassword()) return;
        if (node.isVisibleToUser()) {
            String t = node.getText() != null ? node.getText().toString().trim() : "";
            String d = node.getContentDescription() != null ? node.getContentDescription().toString().trim() : "";
            String val = t.length() >= d.length() ? t : d;
            if (val.length() >= 38 && val.length() <= 700 && !out.contains(val)) {
                out.add(val);
            }
        }
        for (int i = 0; i < node.getChildCount() && out.size() < limit; i++) {
            AccessibilityNodeInfo ch = node.getChild(i);
            if (ch != null) {
                collectLongTexts(ch, out, limit);
                ch.recycle();
            }
        }
    }

    private void runLinkedInPostWorkflow(String person, boolean draftComment, String commentText) {
        String pName = (person == null ? "" : person.trim());
        showHud("[1/5] Opening LinkedIn...");
        String url = pName.isEmpty()
            ? "https://www.linkedin.com/feed/"
            : "https://www.linkedin.com/search/results/content/?keywords=" + URLEncoder.encode(pName);
        if (!launchUriOrPkg(url, "com.linkedin.android")) {
            deliverResultToApp("Could not launch LinkedIn (`com.linkedin.android`).");
            return;
        }
        waitForPackage("com.linkedin.android", 4500L);
        sleepMs(2400L);
        if (workflowCancel.get()) return;

        if (!pName.isEmpty()) {
            showHud("[2/5] Filtering posts for " + pName + "...");
            if (!tapNodeByResIdOrText(null, "Posts", true, 1800L)) {
                tapNodeByResIdOrText(null, pName, true, 1800L);
            }
            sleepMs(1800L);
            if (workflowCancel.get()) return;
        }

        showHud("[3/5] Reading latest post...");
        scrollBlocking("down");
        sleepMs(950L);
        List<String> snippets = extractLongTexts(6);

        StringBuilder sb = new StringBuilder();
        if (!pName.isEmpty()) sb.append("Latest LinkedIn post for ").append(pName).append(": ");
        else sb.append("Visible LinkedIn post: ");
        if (snippets.isEmpty()) {
            sb.append("Could not verify post text on screen yet. LinkedIn may still be loading or needs one scroll.");
        } else {
            int added = 0;
            for (String sn : snippets) {
                if (added++ >= 2) break;
                sb.append(sn.replace("\n", " ")).append(" ");
            }
        }

        if (draftComment) {
            showHud("[4/5] Opening Comment box...");
            boolean tappedC = tapNodeByResIdOrText(null, "Comment", true, 2400L);
            sleepMs(900L);
            String cText = (commentText == null || commentText.trim().isEmpty())
                ? "Great insight — appreciate you sharing this perspective!"
                : commentText.trim();
            if (tappedC && typeIntoBestInputBlocking(cText, false)) {
                showHud("Comment ready — verify & tap Post");
                sLastWorkflowResult = sb.toString().trim() + " Comment drafted in box — paused before Post for your confirmation.";
                return;
            }
        }
        showHud("[5/5] Summary verified — returning...");
        sleepMs(500L);
        deliverResultToApp(sb.toString().trim());
    }

    private void runGeminiImageWorkflow(String prompt) {
        String cleanPrompt = (prompt == null || prompt.trim().isEmpty())
            ? "Minimalist sleek monochrome futuristic desk setup"
            : prompt.trim();
        showHud("[1/4] Opening Google Gemini...");
        boolean opened = launchUriOrPkg("", "com.google.android.apps.bard");
        if (!opened) launchUriOrPkg("https://gemini.google.com/app", "");
        waitForPackage("com.google.android.apps.bard", 4500L);
        sleepMs(2000L);
        if (workflowCancel.get()) return;

        showHud("[2/4] Entering image prompt...");
        String fullPrompt = cleanPrompt.toLowerCase(Locale.ROOT).contains("image")
            ? cleanPrompt
            : ("Generate an image of: " + cleanPrompt);
        boolean typed = typeIntoBestInputBlocking(fullPrompt, false);
        if (!typed) {
            tapNodeByResIdOrText(null, "Ask Gemini", true, 2000L);
            sleepMs(400L);
            typed = typeIntoBestInputBlocking(fullPrompt, false);
        }
        if (!typed) {
            deliverResultToApp("Opened Gemini, but could not verify typing the prompt into the input box.");
            return;
        }
        sleepMs(600L);
        if (workflowCancel.get()) return;

        showHud("[3/4] Tapping Generate in Gemini...");
        boolean sent = tapNodeByResIdOrText(null, "Send", true, 2000L);
        if (!sent) sent = tapNodeByResIdOrText(null, "Submit", true, 1500L);
        showHud(sent ? "[4/4] Gemini generating image!" : "Prompt ready — tap Send arrow");
        sLastWorkflowResult = sent
            ? ("Verified Gemini prompt sent for: " + cleanPrompt + ". Save/share once generated.")
            : ("Typed image prompt into Gemini for: " + cleanPrompt + ". Tap Send arrow to start generation.");
    }

    private void runSocialMessageWorkflow(String platform, String recipient, String message) {
        String pkg = resolvePackage(platform);
        showHud("[1/4] Opening " + platform + "...");
        if (!pkg.isEmpty()) launchUriOrPkg("", pkg);
        else launchUriOrPkg("", "com.whatsapp");
        if (!pkg.isEmpty()) waitForPackage(pkg, 4500L);
        sleepMs(1800L);
        if (workflowCancel.get()) return;

        if (recipient != null && !recipient.trim().isEmpty()) {
            showHud("[2/4] Finding " + recipient + "...");
            tapNodeByResIdOrText(null, "Search", true, 2200L);
            sleepMs(450L);
            typeIntoBestInputBlocking(recipient.trim(), true);
            sleepMs(1400L);
            tapNodeByResIdOrText(null, recipient.trim(), true, 2200L);
            sleepMs(1000L);
        }
        if (workflowCancel.get()) return;
        if (message != null && !message.trim().isEmpty()) {
            showHud("[3/4] Typing verified draft...");
            typeIntoBestInputBlocking(message.trim(), false);
        }
        showHud("[4/4] Paused — verify & tap Send");
        sLastWorkflowResult = "Draft ready for " + recipient + " on " + platform + " (paused before Send for your confirmation).";
    }

    // ── Core Utilities ────────────────────────────────────────────────────────
    private static String safePkg(AccessibilityNodeInfo node) {
        return (node != null && node.getPackageName() != null) ? node.getPackageName().toString() : "";
    }

    private static boolean isSensitivePackage(String pkg) {
        String low = (pkg == null ? "" : pkg).toLowerCase(Locale.ROOT);
        for (String tok : SENSITIVE_PKG_TOKENS) {
            if (low.contains(tok)) return true;
        }
        return false;
    }

    private static boolean isBlockedTapLabel(String label) {
        String low = (label == null ? "" : label).trim().toLowerCase(Locale.ROOT);
        for (String tok : HIGH_RISK_TAP_TOKENS) {
            if (low.contains(tok)) return true;
        }
        return false;
    }

    private AccessibilityNodeInfo findClickableAncestor(AccessibilityNodeInfo node) {
        AccessibilityNodeInfo cur = node;
        for (int i = 0; i < 4 && cur != null; i++) {
            if (cur.isClickable()) return cur;
            cur = cur.getParent();
        }
        return node;
    }

    private void collectClickableBounds(AccessibilityNodeInfo node, List<Rect> out, int limit) {
        if (node == null || out.size() >= limit) return;
        if (node.isVisibleToUser() && !node.isPassword()) {
            if (node.isClickable()) {
                Rect r = new Rect();
                node.getBoundsInScreen(r);
                if (r.width() > 36 && r.height() > 36 && r.centerX() > 0 && r.centerY() > 0) {
                    out.add(r);
                }
            }
        }
        for (int i = 0; i < node.getChildCount() && out.size() < limit; i++) {
            AccessibilityNodeInfo ch = node.getChild(i);
            if (ch != null) {
                collectClickableBounds(ch, out, limit);
                ch.recycle();
            }
        }
    }

    private void collectScreenContent(AccessibilityNodeInfo node, List<String> texts, List<String> buttons, int maxItems) {
        if (node == null || (texts.size() >= maxItems && buttons.size() >= 18)) return;
        if (node.isPassword()) return;
        if (node.isVisibleToUser()) {
            String t = node.getText() != null ? node.getText().toString().trim() : "";
            String d = node.getContentDescription() != null ? node.getContentDescription().toString().trim() : "";
            String val = !t.isEmpty() ? t : d;
            if (!val.isEmpty() && val.length() <= 650) {
                if (node.isClickable() && buttons.size() < 18 && val.length() <= 80 && !buttons.contains(val)) {
                    buttons.add(val);
                } else if (texts.size() < maxItems && !texts.contains(val)) {
                    texts.add(val);
                }
            }
        }
        for (int i = 0; i < node.getChildCount(); i++) {
            AccessibilityNodeInfo ch = node.getChild(i);
            if (ch != null) {
                collectScreenContent(ch, texts, buttons, maxItems);
                ch.recycle();
            }
        }
    }

    public String readActiveScreenJson() {
        try {
            AccessibilityNodeInfo root = getRootInActiveWindow();
            if (root == null) return "{\"ok\":false,\"message\":\"No active screen accessible right now.\"}";
            String pkg = safePkg(root);
            if (isSensitivePackage(pkg)) {
                root.recycle();
                return "{\"ok\":false,\"blocked\":true,\"message\":\"Privacy shield blocked reading sensitive banking/auth app.\"}";
            }
            List<String> texts = new ArrayList<>();
            List<String> buttons = new ArrayList<>();
            collectScreenContent(root, texts, buttons, 26);
            root.recycle();

            JSONObject out = new JSONObject();
            out.put("ok", true);
            out.put("package", pkg);
            out.put("texts", new JSONArray(texts));
            out.put("buttons", new JSONArray(buttons));
            out.put("ui_hash", (pkg + "|" + texts.toString() + "|" + buttons.toString()).hashCode());
            StringBuilder summary = new StringBuilder("Screen (").append(pkg).append("): ");
            int count = 0;
            for (String s : texts) {
                if (count++ >= 6) break;
                summary.append(s).append(" | ");
            }
            if (!buttons.isEmpty()) {
                summary.append("Buttons: ");
                int bc = 0;
                for (String b : buttons) {
                    if (bc++ >= 6) break;
                    summary.append("[").append(b).append("] ");
                }
            }
            out.put("message", summary.toString().trim());
            return out.toString();
        } catch (Exception e) {
            return "{\"ok\":false,\"message\":\"Screen read failed.\"}";
        }
    }

    public String tapByText(String query) {
        if (query == null || query.trim().isEmpty()) {
            return "{\"ok\":false,\"message\":\"Button text is empty.\"}";
        }
        String raw = query.trim();
        boolean confirmed = false;
        if (raw.toLowerCase(Locale.ROOT).startsWith("confirm:")) {
            confirmed = true;
            raw = raw.substring(8).trim();
        }
        if (!confirmed && isBlockedTapLabel(raw)) {
            return "{\"ok\":false,\"blocked\":true,\"message\":\"MuseSentinel blocked tapping '" + raw.replace("\"", "") + "'.\"}";
        }
        boolean ok = tapNodeByResIdOrText(null, raw, false, 1600L);
        return ok
            ? "{\"ok\":true,\"message\":\"Hovering and tapping '" + raw.replace("\"", "") + "'.\"}"
            : "{\"ok\":false,\"message\":\"Could not find '" + raw.replace("\"", "") + "' on screen.\"}";
    }

    private static class BestNode {
        AccessibilityNodeInfo node = null;
        int score = 0;
        String label = "";
    }

    private void findBestMatchingNode(AccessibilityNodeInfo node, String needle, String[] tokens, BestNode best) {
        if (node == null) return;
        if (node.isVisibleToUser() && !node.isPassword()) {
            String rawT = node.getText() != null ? node.getText().toString().trim() : "";
            String rawD = node.getContentDescription() != null ? node.getContentDescription().toString().trim() : "";
            String chosen = !rawT.isEmpty() ? rawT : rawD;
            String t = rawT.toLowerCase(Locale.ROOT);
            String d = rawD.toLowerCase(Locale.ROOT);
            int score = 0;
            if (t.equals(needle) || d.equals(needle)) score = 120;
            else if (t.startsWith(needle) || d.startsWith(needle)) score = 85;
            else if (t.contains(needle) || d.contains(needle)) score = 65;
            else if (tokens.length > 0 && (!t.isEmpty() || !d.isEmpty())) {
                int hits = 0;
                String combo = t + " " + d;
                for (String tok : tokens) {
                    if (tok.length() >= 2 && combo.contains(tok)) hits++;
                }
                if (hits > 0) score = hits * 22;
            }
            if (score > 0) {
                if (node.isClickable()) score += 18;
                if (node.isEditable()) score += 14;
                if (chosen.length() <= 40) score += 6;
                if (score > best.score) {
                    best.score = score;
                    best.node = node;
                    best.label = chosen;
                }
            }
        }
        for (int i = 0; i < node.getChildCount(); i++) {
            AccessibilityNodeInfo ch = node.getChild(i);
            if (ch != null) {
                findBestMatchingNode(ch, needle, tokens, best);
                ch.recycle();
            }
        }
    }

    private boolean dispatchTapGesture(float x, float y) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.N) return false;
        Path p = new Path();
        p.moveTo(x, y);
        GestureDescription gd = new GestureDescription.Builder()
            .addStroke(new GestureDescription.StrokeDescription(p, 0, 55))
            .build();
        return dispatchGesture(gd, null, null);
    }

    private void scrollInternal(String dir, Runnable onDone) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.N) {
            if (onDone != null) onDone.run();
            return;
        }
        String d = (dir == null ? "down" : dir.trim().toLowerCase(Locale.ROOT));
        updateScreenMetrics();
        float x1 = screenW * 0.5f, y1 = screenH * 0.72f, x2 = screenW * 0.5f, y2 = screenH * 0.28f;
        if (d.contains("up")) { y1 = screenH * 0.30f; y2 = screenH * 0.74f; }
        else if (d.contains("left")) { x1 = screenW * 0.80f; y1 = screenH * 0.50f; x2 = screenW * 0.20f; y2 = screenH * 0.50f; }
        else if (d.contains("right")) { x1 = screenW * 0.20f; y1 = screenH * 0.50f; x2 = screenW * 0.80f; y2 = screenH * 0.50f; }
        final float fx1 = x1, fy1 = y1, fx2 = x2, fy2 = y2;
        glideCursorTo(fx1, fy1, 200L, () -> {
            Path p = new Path();
            p.moveTo(fx1, fy1);
            p.lineTo(fx2, fy2);
            GestureDescription gd = new GestureDescription.Builder()
                .addStroke(new GestureDescription.StrokeDescription(p, 0, 320))
                .build();
            dispatchGesture(gd, null, null);
            if (onDone != null) mainHandler.postDelayed(onDone, 360L);
        });
    }

    public String scroll(String dir) {
        scrollInternal(dir, null);
        return "{\"ok\":true,\"message\":\"Scrolling " + (dir == null ? "down" : dir) + " on your phone.\"}";
    }

    public String typeTextSafely(String text) {
        if (text == null || text.isEmpty()) {
            return "{\"ok\":false,\"message\":\"Text to type is empty.\"}";
        }
        boolean ok = typeIntoBestInputBlocking(text, false);
        return ok
            ? "{\"ok\":true,\"message\":\"Typed text safely (verified input box; review before Send/Post).\"}"
            : "{\"ok\":false,\"message\":\"No non-password text box found. Tap a search or comment box first.\"}";
    }

    private AccessibilityNodeInfo findFirstEditable(AccessibilityNodeInfo node) {
        if (node == null) return null;
        if (node.isVisibleToUser() && node.isEditable() && !node.isPassword()) return node;
        for (int i = 0; i < node.getChildCount(); i++) {
            AccessibilityNodeInfo ch = node.getChild(i);
            if (ch != null) {
                AccessibilityNodeInfo hit = findFirstEditable(ch);
                if (hit != null) return hit;
                ch.recycle();
            }
        }
        return null;
    }

    public String navigateGlobal(String action) {
        String a = (action == null ? "" : action.trim().toLowerCase(Locale.ROOT));
        int code = -1;
        if (a.contains("back")) code = GLOBAL_ACTION_BACK;
        else if (a.contains("home")) code = GLOBAL_ACTION_HOME;
        else if (a.contains("recent")) code = GLOBAL_ACTION_RECENTS;
        else if (a.contains("notif")) code = GLOBAL_ACTION_NOTIFICATIONS;
        else if (a.contains("quick")) code = GLOBAL_ACTION_QUICK_SETTINGS;
        if (code < 0) return "{\"ok\":false,\"message\":\"Unknown navigation action.\"}";
        boolean ok = performGlobalAction(code);
        return "{\"ok\":" + ok + ",\"message\":\"" + (ok ? "Performed " + a + "." : "Action failed.") + "\"}";
    }

    /** Strict monochrome OLED titanium/white hovering cursor drawn over active apps. */
    private static class HoverCursorView extends View {
        private final Paint haloPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint ringPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint corePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private float pulseScale = 1.0f;

        HoverCursorView(Context ctx) {
            super(ctx);
            haloPaint.setColor(Color.argb(64, 255, 255, 255));
            haloPaint.setStyle(Paint.Style.FILL);
            ringPaint.setColor(Color.argb(240, 255, 255, 255));
            ringPaint.setStyle(Paint.Style.STROKE);
            ringPaint.setStrokeWidth(3.5f);
            corePaint.setColor(Color.WHITE);
            corePaint.setStyle(Paint.Style.FILL);
        }

        void pulse() {
            ValueAnimator va = ValueAnimator.ofFloat(1.0f, 1.42f, 1.0f);
            va.setDuration(260L);
            va.addUpdateListener(a -> {
                pulseScale = (float) a.getAnimatedValue();
                invalidate();
            });
            va.start();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            float cx = getWidth() / 2f;
            float cy = getHeight() / 2f;
            float baseR = Math.min(cx, cy) * 0.62f;
            canvas.drawCircle(cx, cy, baseR * pulseScale, haloPaint);
            canvas.drawCircle(cx, cy, baseR * 0.68f, ringPaint);
            canvas.drawCircle(cx, cy, baseR * 0.22f, corePaint);
        }
    }

    /** Monochrome OLED corner-reticle overlay drawn around the exact UI node being analyzed or locked. */
    private static class TargetBoxOverlayView extends View {
        private final Paint fillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint tagBgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint tagTextPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private Rect targetRect = null;
        private String tagText = "";
        private boolean locked = false;

        TargetBoxOverlayView(Context ctx) {
            super(ctx);
            fillPaint.setStyle(Paint.Style.FILL);
            strokePaint.setStyle(Paint.Style.STROKE);
            strokePaint.setStrokeCap(Paint.Cap.SQUARE);
            tagBgPaint.setStyle(Paint.Style.FILL);
            tagTextPaint.setColor(Color.BLACK);
            tagTextPaint.setTextSize(TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 10, ctx.getResources().getDisplayMetrics()));
            tagTextPaint.setFakeBoldText(true);
        }

        void setTarget(Rect rect, String label, boolean isLocked) {
            this.targetRect = rect;
            this.tagText = label == null ? "" : label;
            this.locked = isLocked;
            setVisibility(View.VISIBLE);
            invalidate();
        }

        void clearTarget() {
            this.targetRect = null;
            this.tagText = "";
            invalidate();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            if (targetRect == null || targetRect.isEmpty()) return;

            float pad = 6f;
            float l = Math.max(4f, targetRect.left - pad);
            float t = Math.max(4f, targetRect.top - pad);
            float r = Math.min(getWidth() - 4f, targetRect.right + pad);
            float b = Math.min(getHeight() - 4f, targetRect.bottom + pad);
            float corner = Math.min(26f, Math.min(r - l, b - t) * 0.32f);

            fillPaint.setColor(locked ? Color.argb(44, 255, 255, 255) : Color.argb(20, 255, 255, 255));
            canvas.drawRect(l, t, r, b, fillPaint);

            // Subtle full border
            strokePaint.setColor(locked ? Color.argb(120, 255, 255, 255) : Color.argb(70, 255, 255, 255));
            strokePaint.setStrokeWidth(2f);
            canvas.drawRect(l, t, r, b, strokePaint);

            // Bold L-shaped machined corner reticles
            strokePaint.setColor(locked ? Color.WHITE : Color.argb(215, 255, 255, 255));
            strokePaint.setStrokeWidth(locked ? 6f : 4f);
            // Top-left
            canvas.drawLine(l, t, l + corner, t, strokePaint);
            canvas.drawLine(l, t, l, t + corner, strokePaint);
            // Top-right
            canvas.drawLine(r - corner, t, r, t, strokePaint);
            canvas.drawLine(r, t, r, t + corner, strokePaint);
            // Bottom-left
            canvas.drawLine(l, b, l + corner, b, strokePaint);
            canvas.drawLine(l, b - corner, l, b, strokePaint);
            // Bottom-right
            canvas.drawLine(r - corner, b, r, b, strokePaint);
            canvas.drawLine(r, b - corner, r, b, strokePaint);

            // Compact monochrome tag above or below reticle
            if (!tagText.isEmpty()) {
                float tw = tagTextPaint.measureText(tagText);
                float th = 34f;
                float bx = Math.max(8f, Math.min(getWidth() - tw - 28f, l));
                float by = (t > th + 12f) ? (t - th - 6f) : Math.min(getHeight() - th - 8f, b + 6f);
                tagBgPaint.setColor(locked ? Color.WHITE : Color.argb(235, 235, 235, 235));
                canvas.drawRoundRect(bx, by, bx + tw + 20f, by + th, 8f, 8f, tagBgPaint);
                canvas.drawText(tagText, bx + 10f, by + th - 10f, tagTextPaint);
            }
        }
    }
}
