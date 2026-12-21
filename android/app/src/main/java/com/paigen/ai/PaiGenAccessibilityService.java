package com.paigen.ai;

import android.accessibilityservice.AccessibilityService;
import android.accessibilityservice.GestureDescription;
import android.animation.Animator;
import android.animation.AnimatorListenerAdapter;
import android.animation.ValueAnimator;
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.DisplayMetrics;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;
import android.view.animation.DecelerateInterpolator;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * PaiGen AI Genuine Phone Operator (`AccessibilityService` + Animated Hover Cursor Overlay).
 *
 * Capabilities (zero root required):
 * - Smooth animated glowing cyan cursor hovering over ANY app (`TYPE_ACCESSIBILITY_OVERLAY`).
 * - Reads visible text/buttons from active non-sensitive apps.
 * - Real gestures: tap by label, tap coordinates, smooth scroll/swipe, Back/Home/Recents.
 * - Safe typing into focused search/comment boxes (`ACTION_SET_TEXT`) — NEVER auto-submits!
 *
 * Privacy & Security Wall:
 * - Hard-blocks banking, UPI, payment, authenticator, and password-manager apps + password fields.
 */
public class PaiGenAccessibilityService extends AccessibilityService {
    private static volatile PaiGenAccessibilityService sInstance = null;

    private static final List<String> SENSITIVE_PKG_TOKENS = Arrays.asList(
        "paisa", "phonepe", "paytm", "bhim", "upi", "sbi", "hdfc", "icici", "axis",
        "kotak", "bobworld", "canara", "pnb", "cred", "bank", "bankofbaroda", "mconnect",
        "digilocker", "mirae", "gpay", "wallet",
        "1password", "bitwarden", "lastpass", "keepass", "dashlane", "authenticator",
        "authy", "totp"
    );

    private WindowManager wm;
    private HoverCursorView cursorView;
    private WindowManager.LayoutParams cursorParams;
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private volatile boolean cursorAttached = false;
    private volatile boolean ambientHoverActive = false;
    private volatile float curX = 360f;
    private volatile float curY = 720f;
    private int screenW = 1080;
    private int screenH = 2400;

    private final Runnable ambientHoverTick = new Runnable() {
        @Override
        public void run() {
            if (!ambientHoverActive || sInstance == null) return;
            try {
                AccessibilityNodeInfo root = getRootInActiveWindow();
                if (root != null && !isSensitivePackage(safePkg(root))) {
                    List<Rect> targets = new ArrayList<>();
                    collectClickableBounds(root, targets, 18);
                    root.recycle();
                    if (!targets.isEmpty()) {
                        Rect r = targets.get((int) (Math.random() * targets.size()));
                        glideCursorTo(r.exactCenterX(), r.exactCenterY(), 680L, null);
                        mainHandler.postDelayed(this, 1350L);
                        return;
                    }
                }
            } catch (Exception ignored) {
            }
            // Gentle fallback patrol inside safe mid-screen bounds
            float tx = screenW * (0.20f + (float) Math.random() * 0.60f);
            float ty = screenH * (0.22f + (float) Math.random() * 0.56f);
            glideCursorTo(tx, ty, 720L, null);
            mainHandler.postDelayed(this, 1400L);
        }
    };

    public static PaiGenAccessibilityService getInstance() {
        return sInstance;
    }

    public static boolean isServiceEnabled() {
        return sInstance != null;
    }

    @Override
    protected void onServiceConnected() {
        super.onServiceConnected();
        sInstance = this;
        wm = (WindowManager) getSystemService(Context.WINDOW_SERVICE);
        updateScreenMetrics();
        mainHandler.post(this::ensureCursorOverlay);
    }

    @Override
    public void onAccessibilityEvent(AccessibilityEvent event) {
        // Lightweight passive hook — zero background scraping or logging
    }

    @Override
    public void onInterrupt() {
        setAmbientHover(false);
    }

    @Override
    public void onDestroy() {
        setAmbientHover(false);
        removeCursorOverlay();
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
        } catch (Exception ignored) {
        }
    }

    private void ensureCursorOverlay() {
        if (cursorAttached || wm == null) return;
        try {
            int sizePx = dp(44);
            cursorView = new HoverCursorView(this);
            cursorParams = new WindowManager.LayoutParams(
                sizePx,
                sizePx,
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
        } catch (Exception ignored) {
        }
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

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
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
            anim.setDuration(Math.max(120L, durationMs));
            anim.setInterpolator(new DecelerateInterpolator());
            anim.addUpdateListener(a -> {
                float t = (float) a.getAnimatedValue();
                // Slight natural arc offset (subtle Muse/human Bezier feel)
                float arc = (float) (Math.sin(t * Math.PI) * 28f);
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
                    if (!ambientHoverActive) {
                        mainHandler.postDelayed(() -> {
                            if (!ambientHoverActive && cursorView != null) {
                                cursorView.setVisibility(View.INVISIBLE);
                            }
                        }, 900L);
                    }
                }
            });
            anim.start();
        });
    }

    public String setAmbientHover(boolean enable) {
        ambientHoverActive = enable;
        mainHandler.removeCallbacks(ambientHoverTick);
        if (enable) {
            updateScreenMetrics();
            mainHandler.post(this::ensureCursorOverlay);
            mainHandler.postDelayed(ambientHoverTick, 120L);
            return "{\"ok\":true,\"message\":\"Phone hover cursor is now ACTIVE and gliding over screen targets.\"}";
        }
        mainHandler.post(() -> {
            if (cursorView != null) cursorView.setVisibility(View.INVISIBLE);
        });
        return "{\"ok\":true,\"message\":\"Phone hover cursor stopped.\"}";
    }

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

    private void collectClickableBounds(AccessibilityNodeInfo node, List<Rect> out, int limit) {
        if (node == null || out.size() >= limit) return;
        if (node.isVisibleToUser() && node.isClickable() && !node.isPassword()) {
            Rect r = new Rect();
            node.getBoundsInScreen(r);
            if (r.width() > 36 && r.height() > 36 && r.centerX() > 0 && r.centerY() > 0) {
                out.add(r);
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
        if (node.isPassword()) return; // NEVER read password fields
        if (node.isVisibleToUser()) {
            String t = node.getText() != null ? node.getText().toString().trim() : "";
            String d = node.getContentDescription() != null ? node.getContentDescription().toString().trim() : "";
            String val = !t.isEmpty() ? t : d;
            if (!val.isEmpty() && val.length() <= 140) {
                if (node.isClickable() && buttons.size() < 18 && !buttons.contains(val)) {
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
            collectScreenContent(root, texts, buttons, 24);
            root.recycle();

            JSONObject out = new JSONObject();
            out.put("ok", true);
            out.put("package", pkg);
            out.put("texts", new JSONArray(texts));
            out.put("buttons", new JSONArray(buttons));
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
            return "{\"ok\":false,\"message\":\"Screen read failed: " + String.valueOf(e.getMessage()).replace("\"", "") + "\"}";
        }
    }

    private static final List<String> HIGH_RISK_TAP_TOKENS = Arrays.asList(
        "pay now", "send money", "confirm payment", "place order",
        "delete account", "factory reset", "uninstall", "transfer money",
        "send otp", "submit payment"
    );

    private static boolean isBlockedTapLabel(String label) {
        String low = (label == null ? "" : label).trim().toLowerCase(Locale.ROOT);
        for (String tok : HIGH_RISK_TAP_TOKENS) {
            if (low.contains(tok)) return true;
        }
        return false;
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
        String needle = raw.toLowerCase(Locale.ROOT);
        if (!confirmed && isBlockedTapLabel(needle)) {
            return "{\"ok\":false,\"blocked\":true,\"message\":\"MuseSentinel blocked tapping high-risk button '" + raw.replace("\"", "") + "'. Say 'confirm: " + raw.replace("\"", "") + "' if intentional.\"}";
        }
        try {
            AccessibilityNodeInfo root = getRootInActiveWindow();
            if (root == null) return "{\"ok\":false,\"message\":\"No active window.\"}";
            String pkg = safePkg(root);
            if (isSensitivePackage(pkg)) {
                root.recycle();
                return "{\"ok\":false,\"blocked\":true,\"message\":\"Blocked tapping inside sensitive banking/auth app.\"}";
            }
            BestNode scored = new BestNode();
            findBestMatchingNode(root, needle, needle.split("\\s+"), scored);
            if (scored.node == null) {
                root.recycle();
                return "{\"ok\":false,\"message\":\"Could not find '" + raw.replace("\"", "") + "' on screen.\"}";
            }
            String matchedLabel = !scored.label.isEmpty() ? scored.label : raw;
            if (!confirmed && isBlockedTapLabel(matchedLabel)) {
                root.recycle();
                return "{\"ok\":false,\"blocked\":true,\"message\":\"MuseSentinel blocked tapping '" + matchedLabel.replace("\"", "") + "'.\"}";
            }
            Rect bounds = new Rect();
            scored.node.getBoundsInScreen(bounds);
            final AccessibilityNodeInfo clickTarget = AccessibilityNodeInfo.obtain(scored.node);
            final float tx = bounds.exactCenterX();
            final float ty = bounds.exactCenterY();
            root.recycle();
            glideCursorTo(tx, ty, 380L, () -> {
                try {
                    boolean tapped = dispatchTapGesture(tx, ty);
                    if (!tapped) {
                        clickTarget.performAction(AccessibilityNodeInfo.ACTION_CLICK);
                    }
                } catch (Exception ignored) {
                } finally {
                    try { clickTarget.recycle(); } catch (Exception ignored) {}
                }
            });
            return "{\"ok\":true,\"matched\":\"" + matchedLabel.replace("\"", "") + "\",\"message\":\"Hovering and tapping '" + matchedLabel.replace("\"", "") + "' on your phone.\"}";
        } catch (Exception e) {
            return "{\"ok\":false,\"message\":\"Tap failed.\"}";
        }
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
            if (t.equals(needle) || d.equals(needle)) {
                score = 120;
            } else if (t.startsWith(needle) || d.startsWith(needle)) {
                score = 85;
            } else if (t.contains(needle) || d.contains(needle)) {
                score = 65;
            } else if (tokens.length > 0 && (!t.isEmpty() || !d.isEmpty())) {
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
        GestureDescription.StrokeDescription stroke = new GestureDescription.StrokeDescription(p, 0, 55);
        GestureDescription gd = new GestureDescription.Builder().addStroke(stroke).build();
        return dispatchGesture(gd, null, null);
    }

    public String scroll(String dir) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.N) {
            return "{\"ok\":false,\"message\":\"Gesture scrolling requires Android 7+.\"}";
        }
        String d = (dir == null ? "down" : dir.trim().toLowerCase(Locale.ROOT));
        updateScreenMetrics();
        float x1 = screenW * 0.5f, y1 = screenH * 0.72f, x2 = screenW * 0.5f, y2 = screenH * 0.28f;
        if (d.contains("up")) {
            y1 = screenH * 0.30f; y2 = screenH * 0.74f;
        } else if (d.contains("left")) {
            x1 = screenW * 0.80f; y1 = screenH * 0.50f; x2 = screenW * 0.20f; y2 = screenH * 0.50f;
        } else if (d.contains("right")) {
            x1 = screenW * 0.20f; y1 = screenH * 0.50f; x2 = screenW * 0.80f; y2 = screenH * 0.50f;
        }
        final float fx1 = x1, fy1 = y1, fx2 = x2, fy2 = y2;
        glideCursorTo(fx1, fy1, 220L, () -> {
            Path p = new Path();
            p.moveTo(fx1, fy1);
            p.lineTo(fx2, fy2);
            GestureDescription gd = new GestureDescription.Builder()
                .addStroke(new GestureDescription.StrokeDescription(p, 0, 320))
                .build();
            dispatchGesture(gd, null, null);
        });
        return "{\"ok\":true,\"message\":\"Scrolling " + d + " on your phone.\"}";
    }

    public String typeTextSafely(String text) {
        if (text == null || text.isEmpty()) {
            return "{\"ok\":false,\"message\":\"Text to type is empty.\"}";
        }
        try {
            AccessibilityNodeInfo root = getRootInActiveWindow();
            if (root == null) return "{\"ok\":false,\"message\":\"No active window.\"}";
            if (isSensitivePackage(safePkg(root))) {
                root.recycle();
                return "{\"ok\":false,\"blocked\":true,\"message\":\"Privacy shield blocked typing inside banking/auth app.\"}";
            }
            AccessibilityNodeInfo target = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
            if (target == null) {
                target = findFirstEditable(root);
            }
            if (target == null || target.isPassword()) {
                root.recycle();
                return "{\"ok\":false,\"message\":\"No non-password text field found. Tap a search or comment box first.\"}";
            }
            Rect b = new Rect();
            target.getBoundsInScreen(b);
            final AccessibilityNodeInfo inputNode = AccessibilityNodeInfo.obtain(target);
            root.recycle();
            glideCursorTo(b.exactCenterX(), b.exactCenterY(), 300L, () -> {
                try {
                    Bundle args = new Bundle();
                    args.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text);
                    inputNode.performAction(AccessibilityNodeInfo.ACTION_FOCUS);
                    inputNode.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args);
                } catch (Exception ignored) {
                } finally {
                    try { inputNode.recycle(); } catch (Exception ignored) {}
                }
            });
            return "{\"ok\":true,\"message\":\"Typed text into input box on your phone (review before tapping Send/Post).\"}";
        } catch (Exception e) {
            return "{\"ok\":false,\"message\":\"Could not type text.\"}";
        }
    }

    private AccessibilityNodeInfo findFirstEditable(AccessibilityNodeInfo node) {
        if (node == null) return null;
        if (node.isVisibleToUser() && node.isEditable() && !node.isPassword()) {
            return node;
        }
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
        return "{\"ok\":" + ok + ",\"message\":\"" + (ok ? "Performed " + a + " on your phone." : "Action failed.") + "\"}";
    }

    /** Crisp glowing cyan hovering cursor HUD drawn directly above active apps. */
    private static class HoverCursorView extends View {
        private final Paint haloPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint ringPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint corePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private float pulseScale = 1.0f;

        HoverCursorView(Context ctx) {
            super(ctx);
            haloPaint.setColor(Color.argb(95, 0, 229, 255));
            haloPaint.setStyle(Paint.Style.FILL);
            ringPaint.setColor(Color.argb(235, 0, 229, 255));
            ringPaint.setStyle(Paint.Style.STROKE);
            ringPaint.setStrokeWidth(4f);
            corePaint.setColor(Color.WHITE);
            corePaint.setStyle(Paint.Style.FILL);
        }

        void pulse() {
            ValueAnimator va = ValueAnimator.ofFloat(1.0f, 1.38f, 1.0f);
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
            canvas.drawCircle(cx, cy, baseR * 0.24f, corePaint);
        }
    }
}
