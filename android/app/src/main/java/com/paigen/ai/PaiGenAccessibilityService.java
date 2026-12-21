package com.paigen.ai;

import android.accessibilityservice.AccessibilityService;
import android.accessibilityservice.GestureDescription;
import android.animation.Animator;
import android.animation.AnimatorListenerAdapter;
import android.animation.ValueAnimator;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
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

import java.net.URLEncoder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * PaiGen AI v7.3 Native Human Phone Operator (`AccessibilityService` + Live Step HUD).
 *
 * Runs multi-step workflows natively in Java so switching fullscreen to LinkedIn,
 * Gemini, WhatsApp, or Instagram NEVER freezes the execution loop:
 * - Strict monochrome OLED floating cursor + live step HUD with 1-tap STOP button.
 * - Real gestures, IME Enter/Search, clipboard paste fallback, long-post text extraction.
 * - Built-in human workflows:
 *     1. `linkedin_read_post`     (search person -> open posts -> extract text -> return summary)
 *     2. `linkedin_comment_draft` (open post -> tap Comment -> type draft -> PAUSE at Post)
 *     3. `gemini_image`           (open Gemini -> type prompt -> tap Generate inside Gemini)
 *     4. `social_message`         (open social app -> search recipient -> type draft -> PAUSE at Send)
 *
 * Privacy Shield:
 * - Hard-blocks banking, UPI, payment, DigiLocker, Mirae Asset, authenticator & password fields.
 */
public class PaiGenAccessibilityService extends AccessibilityService {
    private static volatile PaiGenAccessibilityService sInstance = null;
    private static volatile String sLastWorkflowResult = "";
    private static volatile long sLastWorkflowResultTs = 0L;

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

    private WindowManager wm;
    private HoverCursorView cursorView;
    private WindowManager.LayoutParams cursorParams;
    private LinearLayout hudPill;
    private TextView hudText;
    private WindowManager.LayoutParams hudParams;
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private volatile boolean cursorAttached = false;
    private volatile boolean hudAttached = false;
    private volatile boolean ambientHoverActive = false;
    private final AtomicBoolean workflowCancel = new AtomicBoolean(false);
    private volatile boolean workflowRunning = false;
    private volatile float curX = 540f;
    private volatile float curY = 1200f;
    private int screenW = 1260;
    private int screenH = 2800;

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

    public static String consumeLastResult() {
        String r = sLastWorkflowResult;
        sLastWorkflowResult = "";
        return r == null ? "" : r;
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
        // Passive hook — zero background scraping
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
        } catch (Exception ignored) {
        }
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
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

    private void showHud(String text) {
        mainHandler.post(() -> {
            if (wm == null) return;
            if (!hudAttached) {
                try {
                    hudPill = new LinearLayout(this);
                    hudPill.setOrientation(LinearLayout.HORIZONTAL);
                    hudPill.setGravity(Gravity.CENTER_VERTICAL);
                    hudPill.setPadding(dp(14), dp(9), dp(10), dp(9));
                    GradientDrawable bg = new GradientDrawable();
                    bg.setColor(Color.argb(238, 8, 8, 8));
                    bg.setCornerRadius(dp(24));
                    bg.setStroke(dp(1), Color.argb(140, 255, 255, 255));
                    hudPill.setBackground(bg);

                    hudText = new TextView(this);
                    hudText.setTextColor(Color.WHITE);
                    hudText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
                    hudText.setMaxWidth(dp(245));
                    hudText.setSingleLine(true);
                    hudPill.addView(hudText);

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
                    lp.leftMargin = dp(10);
                    stopBtn.setLayoutParams(lp);
                    stopBtn.setOnClickListener(v -> stopWorkflow());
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
            anim.setDuration(Math.max(120L, durationMs));
            anim.setInterpolator(new DecelerateInterpolator());
            anim.addUpdateListener(a -> {
                float t = (float) a.getAnimatedValue();
                float arc = (float) (Math.sin(t * Math.PI) * 26f);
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
                    if (!ambientHoverActive && !workflowRunning) {
                        mainHandler.postDelayed(() -> {
                            if (!ambientHoverActive && !workflowRunning && cursorView != null) {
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
            return "{\"ok\":true,\"message\":\"Phone hover cursor is ACTIVE.\"}";
        }
        mainHandler.post(() -> {
            if (cursorView != null) cursorView.setVisibility(View.INVISIBLE);
        });
        return "{\"ok\":true,\"message\":\"Phone hover cursor stopped.\"}";
    }

    // ── Native Multi-Step Human Workflow Engine (Runs Over Any App!) ─────────
    public void stopWorkflow() {
        workflowCancel.set(true);
        workflowRunning = false;
        mainHandler.postDelayed(this::hideHud, 200L);
    }

    public String startWorkflowJson(String jsonSpec) {
        try {
            JSONObject spec = new JSONObject(jsonSpec);
            String type = spec.optString("type", "").trim().toLowerCase(Locale.ROOT);
            if (type.isEmpty()) {
                return "{\"ok\":false,\"message\":\"Missing workflow type.\"}";
            }
            workflowCancel.set(false);
            workflowRunning = true;
            updateScreenMetrics();

            new Thread(() -> {
                try {
                    if ("linkedin_read_post".equals(type)) {
                        runLinkedInPostWorkflow(spec.optString("person", ""), false, "");
                    } else if ("linkedin_comment_draft".equals(type)) {
                        runLinkedInPostWorkflow(spec.optString("person", ""), true, spec.optString("comment", ""));
                    } else if ("gemini_image".equals(type)) {
                        runGeminiImageWorkflow(spec.optString("prompt", ""));
                    } else if ("social_message".equals(type)) {
                        runSocialMessageWorkflow(
                            spec.optString("platform", "whatsapp"),
                            spec.optString("recipient", ""),
                            spec.optString("message", "")
                        );
                    } else {
                        showHud("Unknown workflow: " + type);
                    }
                } catch (Exception e) {
                    showHud("Stopped: " + e.getMessage());
                } finally {
                    workflowRunning = false;
                    mainHandler.postDelayed(this::hideHud, 4200L);
                }
            }, "paigen-human-op").start();

            return "{\"ok\":true,\"message\":\"Started live phone operator (" + type + "). Watch the HUD pill at the top of your screen.\"}";
        } catch (Exception e) {
            return "{\"ok\":false,\"message\":\"Invalid workflow spec.\"}";
        }
    }

    private void sleepMs(long ms) {
        long end = System.currentTimeMillis() + ms;
        while (System.currentTimeMillis() < end && !workflowCancel.get()) {
            try { Thread.sleep(Math.min(120L, end - System.currentTimeMillis())); } catch (InterruptedException ignored) { break; }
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
        if (a.contains("gemini") || a.contains("bard")) return "com.google.android.apps.bard";
        if (a.contains("chatgpt")) return "com.openai.chatgpt";
        if (a.contains("telegram")) return "org.telegram.messenger";
        if (a.contains("discord")) return "com.discord";
        if (a.contains("messenger")) return "com.facebook.orca";
        if (a.contains("reddit")) return "com.reddit.frontpage";
        if (a.contains("youtube")) return "com.google.android.youtube";
        return "";
    }

    private boolean tapNodeBlocking(String needle, long timeoutMs) {
        if (workflowCancel.get()) return false;
        long deadline = System.currentTimeMillis() + timeoutMs;
        String low = needle.trim().toLowerCase(Locale.ROOT);
        while (System.currentTimeMillis() < deadline && !workflowCancel.get()) {
            try {
                AccessibilityNodeInfo root = getRootInActiveWindow();
                if (root != null && !isSensitivePackage(safePkg(root))) {
                    BestNode scored = new BestNode();
                    findBestMatchingNode(root, low, low.split("\\s+"), scored);
                    if (scored.node != null && scored.score >= 30) {
                        if (isBlockedTapLabel(scored.label)) {
                            root.recycle();
                            return false;
                        }
                        Rect b = new Rect();
                        scored.node.getBoundsInScreen(b);
                        final AccessibilityNodeInfo target = AccessibilityNodeInfo.obtain(scored.node);
                        final float tx = b.exactCenterX();
                        final float ty = b.exactCenterY();
                        root.recycle();
                        CountDownLatch latch = new CountDownLatch(1);
                        glideCursorTo(tx, ty, 360L, () -> {
                            try {
                                boolean ok = dispatchTapGesture(tx, ty);
                                if (!ok) {
                                    AccessibilityNodeInfo anc = findClickableAncestor(target);
                                    if (anc != null) anc.performAction(AccessibilityNodeInfo.ACTION_CLICK);
                                }
                            } catch (Exception ignored) {
                            } finally {
                                try { target.recycle(); } catch (Exception ignored) {}
                                latch.countDown();
                            }
                        });
                        latch.await(1500L, TimeUnit.MILLISECONDS);
                        return true;
                    }
                    root.recycle();
                }
            } catch (Exception ignored) {}
            sleepMs(350L);
        }
        return false;
    }

    private boolean typeIntoBestInputBlocking(String text, boolean submitIme) {
        if (workflowCancel.get() || text == null || text.isEmpty()) return false;
        try {
            // Put draft on clipboard too so fallback paste always works
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("PaiGen", text));

            AccessibilityNodeInfo root = getRootInActiveWindow();
            if (root == null || isSensitivePackage(safePkg(root))) {
                if (root != null) root.recycle();
                return false;
            }
            AccessibilityNodeInfo target = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
            if (target == null) target = findFirstEditable(root);
            if (target == null || target.isPassword()) {
                root.recycle();
                return false;
            }
            Rect b = new Rect();
            target.getBoundsInScreen(b);
            final AccessibilityNodeInfo inp = AccessibilityNodeInfo.obtain(target);
            root.recycle();

            CountDownLatch latch = new CountDownLatch(1);
            glideCursorTo(b.exactCenterX(), b.exactCenterY(), 300L, () -> {
                try {
                    inp.performAction(AccessibilityNodeInfo.ACTION_CLICK);
                    inp.performAction(AccessibilityNodeInfo.ACTION_FOCUS);
                    Bundle args = new Bundle();
                    args.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text);
                    boolean setOk = inp.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args);
                    if (!setOk) {
                        inp.performAction(AccessibilityNodeInfo.ACTION_PASTE);
                    }
                    if (submitIme && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                        inp.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.getId());
                    }
                } catch (Exception ignored) {
                } finally {
                    try { inp.recycle(); } catch (Exception ignored) {}
                    latch.countDown();
                }
            });
            latch.await(1800L, TimeUnit.MILLISECONDS);
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    private void scrollBlocking(String dir) {
        CountDownLatch latch = new CountDownLatch(1);
        scrollInternal(dir, latch::countDown);
        try { latch.await(1600L, TimeUnit.MILLISECONDS); } catch (InterruptedException ignored) {}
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
        showHud("[1/5] Opening LinkedIn search...");
        String url = pName.isEmpty()
            ? "https://www.linkedin.com/feed/"
            : "https://www.linkedin.com/search/results/content/?keywords=" + URLEncoder.encode(pName);
        launchUriOrPkg(url, "com.linkedin.android");
        sleepMs(3200L);
        if (workflowCancel.get()) return;

        if (!pName.isEmpty()) {
            showHud("[2/5] Filtering posts for " + pName + "...");
            if (!tapNodeBlocking("Posts", 1800L)) {
                // Already in content search or tap profile
                tapNodeBlocking(pName, 2000L);
            }
            sleepMs(2000L);
            if (workflowCancel.get()) return;
        }

        showHud("[3/5] Reading latest post...");
        scrollBlocking("down");
        sleepMs(1100L);
        List<String> snippets = extractLongTexts(6);

        StringBuilder sb = new StringBuilder();
        if (!pName.isEmpty()) sb.append("Latest LinkedIn post snippet for ").append(pName).append(":\n\n");
        else sb.append("Visible LinkedIn post:\n\n");
        if (snippets.isEmpty()) {
            sb.append("Could not extract post text yet — LinkedIn may still be loading or requires scrolling once to the post card.");
        } else {
            int added = 0;
            for (String sn : snippets) {
                if (added++ >= 2) break;
                sb.append("• ").append(sn.replace("\n", " ")).append("\n");
            }
        }

        if (draftComment) {
            showHud("[4/5] Opening Comment box...");
            boolean tappedC = tapNodeBlocking("Comment", 2600L);
            sleepMs(1100L);
            String cText = (commentText == null || commentText.trim().isEmpty())
                ? "Great insight — appreciate you sharing this perspective!"
                : commentText.trim();
            if (tappedC) {
                typeIntoBestInputBlocking(cText, false);
                showHud("Draft ready — verify & tap Post");
                sLastWorkflowResult = sb.toString() + "\nComment drafted in LinkedIn box (paused before Post for your confirmation).";
                return;
            }
        }

        showHud("[5/5] Summary ready — returning...");
        sleepMs(600L);
        deliverResultToApp(sb.toString().trim());
    }

    private void runGeminiImageWorkflow(String prompt) {
        String cleanPrompt = (prompt == null || prompt.trim().isEmpty())
            ? "Minimalist sleek monochrome futuristic desk setup"
            : prompt.trim();
        showHud("[1/4] Opening Google Gemini...");
        boolean opened = launchUriOrPkg("", "com.google.android.apps.bard");
        if (!opened) {
            launchUriOrPkg("https://gemini.google.com/app", "");
        }
        sleepMs(2800L);
        if (workflowCancel.get()) return;

        showHud("[2/4] Entering image prompt...");
        String fullPrompt = cleanPrompt.toLowerCase(Locale.ROOT).contains("image")
            ? cleanPrompt
            : ("Generate an image of: " + cleanPrompt);
        boolean typed = typeIntoBestInputBlocking(fullPrompt, false);
        if (!typed) {
            tapNodeBlocking("Ask Gemini", 2200L);
            sleepMs(500L);
            typed = typeIntoBestInputBlocking(fullPrompt, false);
        }
        sleepMs(700L);
        if (workflowCancel.get()) return;

        showHud("[3/4] Tapping Generate in Gemini...");
        boolean sent = tapNodeBlocking("Send", 2200L);
        if (!sent) sent = tapNodeBlocking("Submit", 1500L);
        showHud(sent ? "[4/4] Gemini is generating image!" : "Prompt typed — tap Send arrow");
        sLastWorkflowResult = sent
            ? ("Asked Google Gemini to generate: \"" + cleanPrompt + "\". Once rendered, save/share it and say 'post to linkedin'.")
            : ("Typed image prompt into Gemini: \"" + cleanPrompt + "\". Tap the send arrow to generate.");
    }

    private void runSocialMessageWorkflow(String platform, String recipient, String message) {
        String pkg = resolvePackage(platform);
        showHud("[1/4] Opening " + platform + "...");
        if (!pkg.isEmpty()) launchUriOrPkg("", pkg);
        else launchUriOrPkg("", "com.whatsapp");
        sleepMs(2400L);
        if (workflowCancel.get()) return;

        if (recipient != null && !recipient.trim().isEmpty()) {
            showHud("[2/4] Finding " + recipient + "...");
            tapNodeBlocking("Search", 2200L);
            sleepMs(600L);
            typeIntoBestInputBlocking(recipient.trim(), true);
            sleepMs(1600L);
            tapNodeBlocking(recipient.trim(), 2400L);
            sleepMs(1200L);
        }
        if (workflowCancel.get()) return;

        if (message != null && !message.trim().isEmpty()) {
            showHud("[3/4] Typing draft message...");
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
        String needle = raw.toLowerCase(Locale.ROOT);
        if (!confirmed && isBlockedTapLabel(needle)) {
            return "{\"ok\":false,\"blocked\":true,\"message\":\"MuseSentinel blocked tapping '" + raw.replace("\"", "") + "'.\"}";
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
            glideCursorTo(tx, ty, 360L, () -> {
                try {
                    if (!dispatchTapGesture(tx, ty)) {
                        AccessibilityNodeInfo anc = findClickableAncestor(clickTarget);
                        if (anc != null) anc.performAction(AccessibilityNodeInfo.ACTION_CLICK);
                    }
                } catch (Exception ignored) {
                } finally {
                    try { clickTarget.recycle(); } catch (Exception ignored) {}
                }
            });
            return "{\"ok\":true,\"matched\":\"" + matchedLabel.replace("\"", "") + "\",\"message\":\"Hovering and tapping '" + matchedLabel.replace("\"", "") + "'.\"}";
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
            ? "{\"ok\":true,\"message\":\"Typed text safely (review before tapping Send/Post).\"}"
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
}
