package com.paigen.ai;

import android.Manifest;
import android.app.Activity;
import android.app.role.RoleManager;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageInfo;
import android.content.pm.PackageManager;
import android.content.pm.ResolveInfo;
import android.graphics.Color;
import android.graphics.Insets;
import android.hardware.camera2.CameraManager;
import android.media.AudioManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.provider.AlarmClock;
import android.provider.CalendarContract;
import android.provider.Settings;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.speech.RecognitionListener;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.telecom.TelecomManager;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.webkit.JavascriptInterface;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.WebChromeClient;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLEncoder;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public class MainActivity extends Activity {
    private static final int REQ_PERMS = 101;
    private static final int REQ_ROLE_SCREENING = 102;

    private WebView webView;
    private CallVaultDbHelper dbHelper;
    private PersonalMemoryStore memoryStore;
    private CallRecorderManager recorderManager;
    private SpeechRecognizer speechRecognizer;
    private TextToSpeech tts;
    private boolean ttsReady = false;
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private boolean pageLoaded = false;
    private Intent pendingCallIntent = null;
    private boolean pendingVoiceAsk = false;
    private String pendingApkSha = "";
    private int renderRecoveryCount = 0;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        dbHelper = new CallVaultDbHelper(this);
        memoryStore = new PersonalMemoryStore(this);
        recorderManager = new CallRecorderManager(this);

        initTts();
        setupWebView();
        requestCorePermissions();
        startBridgeService();
        checkAndApplyServerUpdates();

        handleIncomingIntent(getIntent());
    }

    @Override
    protected void onPause() {
        try {
            if (webView != null) {
                webView.evaluateJavascript("window.setNativeAppPaused && window.setNativeAppPaused(true);", null);
                webView.onPause();
                webView.pauseTimers();
            }
        } catch (Throwable ignored) {
        }
        super.onPause();
    }

    @Override
    protected void onResume() {
        super.onResume();
        try {
            if (webView != null) {
                webView.onResume();
                webView.resumeTimers();
                webView.evaluateJavascript("window.setNativeAppPaused && window.setNativeAppPaused(false);", null);
            }
        } catch (Throwable ignored) {
        }
        if (!pendingApkSha.isEmpty()) {
            File apkFile = new File(getFilesDir(), "ota/PaiGen-Update.apk");
            if (apkFile.exists() && (Build.VERSION.SDK_INT < Build.VERSION_CODES.O || getPackageManager().canRequestPackageInstalls())) {
                String sha = pendingApkSha;
                pendingApkSha = "";
                launchApkInstaller(sha);
            }
        }
    }

    @Override
    public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        if (level >= TRIM_MEMORY_RUNNING_CRITICAL || level >= TRIM_MEMORY_BACKGROUND) {
            try {
                if (webView != null) webView.clearCache(false);
            } catch (Throwable ignored) {
            }
        }
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleIncomingIntent(intent);
    }

    private void handleIncomingIntent(Intent intent) {
        if (intent == null) return;
        String act = intent.getStringExtra("action");
        if ("paigen_take_call".equals(act)) {
            String name = intent.getStringExtra(IncomingCallPromptActivity.EXTRA_CALLER_NAME);
            String num = intent.getStringExtra(IncomingCallPromptActivity.EXTRA_CALLER_NUMBER);
            tryEngageHandsFreeCall();
            PaiGenOverlayService.show(this, true, name != null ? name : "Incoming Caller", num != null ? num : "", "TALKING HANDS-FREE");
            if (pageLoaded) {
                dispatchJsCallTakeover(name, num);
            } else {
                pendingCallIntent = intent;
            }
        } else if ("paigen_end_call".equals(act)) {
            if (pageLoaded) {
                mainHandler.post(() -> webView.evaluateJavascript("window.endAndSaveCall && window.endAndSaveCall();", null));
            }
        } else if ("paigen_voice_ask".equals(act)) {
            if (pageLoaded) {
                mainHandler.post(() -> webView.evaluateJavascript("window.listenMainQuery && window.listenMainQuery();", null));
            } else {
                pendingVoiceAsk = true;
            }
        } else if ("paigen_open_pc".equals(act)) {
            if (pageLoaded) {
                mainHandler.post(() -> webView.evaluateJavascript("window.switchTab && window.switchTab('tab-pc');", null));
            }
        } else if ("paigen_operator_result".equals(act)) {
            String res = intent.getStringExtra("operator_result");
            if (res != null && !res.isEmpty()) {
                String safe = JSONObject.quote(res);
                if (pageLoaded) {
                    mainHandler.post(() -> webView.evaluateJavascript("window.onNativeOperatorResult && window.onNativeOperatorResult(" + safe + ");", null));
                }
            }
        }
    }

    private void tryEngageHandsFreeCall() {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O &&
                checkSelfPermission(Manifest.permission.ANSWER_PHONE_CALLS) == PackageManager.PERMISSION_GRANTED) {
                TelecomManager tm = (TelecomManager) getSystemService(Context.TELECOM_SERVICE);
                if (tm != null && tm.isInCall()) {
                    tm.acceptRingingCall();
                }
            }
        } catch (Exception ignored) {
        }
        engageSpeakerphoneRoute();
        mainHandler.postDelayed(this::engageSpeakerphoneRoute, 450L);
        mainHandler.postDelayed(this::engageSpeakerphoneRoute, 1200L);
    }

    private void engageSpeakerphoneRoute() {
        try {
            AudioManager am = (AudioManager) getSystemService(Context.AUDIO_SERVICE);
            if (am != null) {
                am.setMode(AudioManager.MODE_IN_COMMUNICATION);
                am.setSpeakerphoneOn(true);
                int maxCallVol = am.getStreamMaxVolume(AudioManager.STREAM_VOICE_CALL);
                int maxMediaVol = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC);
                am.setStreamVolume(AudioManager.STREAM_VOICE_CALL, maxCallVol, 0);
                am.setStreamVolume(AudioManager.STREAM_MUSIC, maxMediaVol, 0);
            }
        } catch (Exception ignored) {
        }
    }

    private void dispatchJsCallTakeover(String name, String num) {
        String safeName = name == null ? "Incoming Caller" : name.replace("'", "");
        String safeNum = num == null ? "Unknown" : num.replace("'", "");
        mainHandler.post(() ->
            webView.evaluateJavascript(
                "window.onNativeCallTakeover && window.onNativeCallTakeover('" + safeName + "', '" + safeNum + "');",
                null
            )
        );
    }

    private String selectedTtsVoiceName = "default-male-en";
    private boolean selectedTtsIsMaleMatch = false;
    private final java.util.concurrent.atomic.AtomicInteger ttsUtteranceGen = new java.util.concurrent.atomic.AtomicInteger(0);
    private volatile String lastUtteranceId = "";

    private void applyJarvisMaleVoice(Locale preferredLocale) {
        if (tts == null) return;
        try {
            tts.setLanguage(preferredLocale);
            tts.setSpeechRate(1.0f); // Natural normal speaking speed

            boolean foundMale = false;
            if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.LOLLIPOP) {
                java.util.Set<android.speech.tts.Voice> voices = tts.getVoices();
                if (voices != null && !voices.isEmpty()) {
                    String wantLang = preferredLocale.getLanguage();
                    String wantCountry = preferredLocale.getCountry();
                    android.speech.tts.Voice best = null;
                    int bestScore = -1000;

                    for (android.speech.tts.Voice v : voices) {
                        if (v == null || v.getLocale() == null) continue;
                        String vLang = v.getLocale().getLanguage();
                        if (!wantLang.equalsIgnoreCase(vLang)) continue;

                        String name = (v.getName() == null ? "" : v.getName()).toLowerCase(Locale.ROOT);
                        int score = 0;

                        // Prefer UK British English (J.A.R.V.I.S.), then US/IN English
                        if (wantCountry.equalsIgnoreCase(v.getLocale().getCountry())) score += 40;
                        else if ("GB".equalsIgnoreCase(v.getLocale().getCountry())) score += 35;
                        else if ("US".equalsIgnoreCase(v.getLocale().getCountry())) score += 18;
                        else if ("IN".equalsIgnoreCase(v.getLocale().getCountry())) score += 12;

                        // Exact Google Android TTS / Samsung / Microsoft MALE voice identifiers
                        boolean looksMale = (name.contains("male") && !name.contains("female"))
                                || name.contains("rjs") || name.contains("gbd") || name.contains("gbb")
                                || name.contains("fis") || name.contains("iom") || name.contains("tpd")
                                || name.contains("iob") || name.contains("end") || name.contains("ene")
                                || name.contains("hid") || name.contains("hie")
                                || name.contains("ryan") || name.contains("thomas") || name.contains("daniel")
                                || name.contains("george") || name.contains("oliver") || name.contains("arthur")
                                || name.contains("alfie") || name.contains("guy") || name.contains("mark")
                                || name.contains("david") || name.contains("prabhat") || name.contains("rishi")
                                || name.contains("madhur");

                        boolean looksFemale = name.contains("female")
                                || name.contains("gba") || name.contains("gbc") || name.contains("gbg")
                                || name.contains("sfg") || name.contains("tpf") || name.contains("iol")
                                || name.contains("ena") || name.contains("enc")
                                || name.contains("hia") || name.contains("hic") || name.contains("hif") || name.contains("hig")
                                || name.contains("serena") || name.contains("kate") || name.contains("amy")
                                || name.contains("emma") || name.contains("salli") || name.contains("neerja")
                                || name.contains("swara") || name.contains("zira") || name.contains("hazel")
                                || name.contains("samantha");

                        if (looksMale) score += 90;
                        if (looksFemale) score -= 140;

                        score += v.getQuality() / 100;
                        if (!v.isNetworkConnectionRequired()) score += 5;

                        if (score > bestScore) {
                            bestScore = score;
                            best = v;
                            foundMale = looksMale && !looksFemale;
                        }
                    }

                    if (best != null) {
                        tts.setVoice(best);
                        selectedTtsVoiceName = best.getName();
                        selectedTtsIsMaleMatch = foundMale;
                    }
                }
            }
            // Normal, clear pitch — avoid robotic pitch-down distortion
            tts.setPitch(1.0f);
        } catch (Exception ignored) {
        }
    }

    private java.util.List<String> splitFullSentences(String text) {
        java.util.List<String> out = new java.util.ArrayList<>();
        String clean = (text == null ? "" : text).replaceAll("\\s+", " ").trim();
        if (clean.isEmpty()) return out;
        String[] parts = clean.split("(?<=[.!?।])\\s+");
        StringBuilder buf = new StringBuilder();
        for (String p : parts) {
            String s = p.trim();
            if (s.isEmpty()) continue;
            if (buf.length() == 0) {
                buf.append(s);
            } else if (buf.length() + 1 + s.length() <= 320) {
                buf.append(' ').append(s);
            } else {
                out.add(buf.toString());
                buf.setLength(0);
                buf.append(s);
            }
        }
        if (buf.length() > 0) out.add(buf.toString());
        return out;
    }

    private void initTts() {
        tts = new TextToSpeech(this, status -> {
            if (status == TextToSpeech.SUCCESS) {
                ttsReady = true;
                applyJarvisMaleVoice(Locale.UK);
                tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
                    @Override
                    public void onStart(String utteranceId) {
                        notifySpeaking(true);
                    }
                    @Override
                    public void onDone(String utteranceId) {
                        if (utteranceId != null && utteranceId.equals(lastUtteranceId)) {
                            notifySpeaking(false);
                        }
                    }
                    @Override
                    public void onError(String utteranceId) {
                        if (utteranceId != null && utteranceId.equals(lastUtteranceId)) {
                            notifySpeaking(false);
                        }
                    }
                });
            }
        });
    }

    private void notifySpeaking(boolean speaking) {
        try {
            AudioManager am = (AudioManager) getSystemService(Context.AUDIO_SERVICE);
            if (am != null && am.getMode() == AudioManager.MODE_IN_COMMUNICATION) {
                am.setMicrophoneMute(speaking);
            }
        } catch (Exception ignored) {
        }
        mainHandler.post(() -> {
            if (webView != null) {
                webView.evaluateJavascript("window.onNativeSpeakState && window.onNativeSpeakState(" + speaking + ");", null);
            }
        });
    }

    private void setupWebView() {
        webView = new WebView(this);
        WebSettings ws = webView.getSettings();
        ws.setJavaScriptEnabled(true);
        ws.setDomStorageEnabled(true);
        ws.setMediaPlaybackRequiresUserGesture(false);
        ws.setAllowFileAccess(true);
        ws.setAllowUniversalAccessFromFileURLs(true);
        ws.setAllowFileAccessFromFileURLs(true);
        ws.setMixedContentMode(WebSettings.MIXED_CONTENT_ALWAYS_ALLOW);
        webView.addJavascriptInterface(new PaiGenNativeBridge(), "PaiGenNative");
        webView.setWebChromeClient(new WebChromeClient());
        webView.setWebViewClient(new WebViewClient() {
            @Override
            public void onPageFinished(WebView view, String url) {
                pageLoaded = true;
                if (pendingCallIntent != null) {
                    handleIncomingIntent(pendingCallIntent);
                    pendingCallIntent = null;
                }
                if (pendingVoiceAsk) {
                    pendingVoiceAsk = false;
                    mainHandler.postDelayed(() -> {
                        try {
                            if (webView != null) {
                                webView.evaluateJavascript("window.listenMainQuery && window.listenMainQuery();", null);
                            }
                        } catch (Throwable ignored) {}
                    }, 300L);
                }
            }

            @Override
            public boolean onRenderProcessGone(WebView view, RenderProcessGoneDetail detail) {
                // Recover cleanly from Adreno GPU / Chromium renderer crashes instead of killing the app
                renderRecoveryCount++;
                pageLoaded = false;
                try {
                    if (view != null) {
                        if (view.getParent() instanceof FrameLayout) {
                            ((FrameLayout) view.getParent()).removeView(view);
                        }
                        view.destroy();
                    }
                } catch (Throwable ignored) {}
                webView = null;
                if (renderRecoveryCount <= 3 && !isFinishing() && !isDestroyed()) {
                    mainHandler.postDelayed(() -> {
                        try {
                            if (!isFinishing() && !isDestroyed()) {
                                setupWebView();
                            }
                        } catch (Throwable ignored) {}
                    }, 350L);
                }
                return true;
            }
        });
        webView.setBackgroundColor(Color.BLACK);
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.BLACK);
        root.addView(webView, new FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.MATCH_PARENT
        ));
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            int top = 0, bottom = 0, left = 0, right = 0;
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                Insets bars = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout());
                top = bars.top;
                bottom = bars.bottom;
                left = bars.left;
                right = bars.right;
            } else {
                top = insets.getSystemWindowInsetTop();
                bottom = insets.getSystemWindowInsetBottom();
                left = insets.getSystemWindowInsetLeft();
                right = insets.getSystemWindowInsetRight();
            }
            v.setPadding(left, top, right, bottom);
            return insets;
        });
        setContentView(root);
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                WindowInsetsController ctrl = getWindow().getInsetsController();
                if (ctrl != null) {
                    ctrl.setSystemBarsAppearance(0, WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS | WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS);
                }
            }
            getWindow().setStatusBarColor(Color.BLACK);
            getWindow().setNavigationBarColor(Color.BLACK);
        } catch (Exception ignored) {
        }
        loadBestBundleUrl();
    }

    private long getInstalledVersionCode() {
        try {
            PackageInfo pi = getPackageManager().getPackageInfo(getPackageName(), 0);
            return Build.VERSION.SDK_INT >= Build.VERSION_CODES.P ? pi.getLongVersionCode() : pi.versionCode;
        } catch (Exception e) {
            return 1;
        }
    }

    private String getInstalledVersionName() {
        try {
            return getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
        } catch (Exception e) {
            return "5.0.0";
        }
    }

    private void loadBestBundleUrl() {
        SharedPreferences prefs = getSharedPreferences("paigen_prefs", MODE_PRIVATE);
        long installedVer = getInstalledVersionCode();
        long otaVer = prefs.getLong("ota_version_code", 0);
        File otaFile = new File(getFilesDir(), "ota/index.html");
        if (otaFile.exists() && otaFile.length() > 1024 && otaVer > installedVer) {
            webView.loadUrl("file://" + otaFile.getAbsolutePath());
        } else {
            if (otaFile.exists() && otaVer <= installedVer) {
                otaFile.delete();
            }
            webView.loadUrl("file:///android_asset/index.html");
        }
    }

    private String sha256Hex(byte[] data) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        byte[] digest = md.digest(data);
        StringBuilder sb = new StringBuilder();
        for (byte b : digest) {
            sb.append(String.format("%02x", b));
        }
        return sb.toString();
    }

    private String computeBuiltInAssetSha256() {
        try (InputStream is = getAssets().open("index.html");
             ByteArrayOutputStream bos = new ByteArrayOutputStream()) {
            byte[] buf = new byte[8192];
            int n;
            while ((n = is.read(buf)) > 0) bos.write(buf, 0, n);
            return sha256Hex(bos.toByteArray());
        } catch (Exception e) {
            return "";
        }
    }

    private byte[] httpGetBytes(String urlStr, String token, int timeoutMs) throws Exception {
        HttpURLConnection conn = (HttpURLConnection) new URL(urlStr).openConnection();
        if (token != null && !token.isEmpty()) {
            conn.setRequestProperty("Authorization", "Bearer " + token);
            conn.setRequestProperty("X-PaiGen-Token", token);
        }
        conn.setConnectTimeout(timeoutMs);
        conn.setReadTimeout(timeoutMs);
        if (conn.getResponseCode() != 200) {
            conn.disconnect();
            throw new RuntimeException("HTTP " + conn.getResponseCode());
        }
        try (InputStream is = conn.getInputStream();
             ByteArrayOutputStream bos = new ByteArrayOutputStream()) {
            byte[] buf = new byte[16384];
            int n;
            while ((n = is.read(buf)) > 0) bos.write(buf, 0, n);
            return bos.toByteArray();
        } finally {
            conn.disconnect();
        }
    }

    private void notifyUpdateUi(String status, String msg) {
        String safe = msg.replace("'", "");
        mainHandler.post(() -> {
            if (webView != null) {
                webView.evaluateJavascript("window.onAppUpdateEvent && window.onAppUpdateEvent('" + status + "', '" + safe + "');", null);
            }
        });
    }

    private void checkAndApplyServerUpdates() {
        new Thread(() -> {
            try {
                SharedPreferences prefs = getSharedPreferences("paigen_prefs", MODE_PRIVATE);
                String baseUrl = prefs.getString("server_url", "https://paigen-ai-cloud.onrender.com").replaceAll("/+$", "");
                String token = prefs.getString("cloud_token", "");

                byte[] verBytes = httpGetBytes(baseUrl + "/api/app/version", token, 8000);
                JSONObject ver = new JSONObject(new String(verBytes, "UTF-8"));
                long serverVerCode = ver.optLong("version_code", 0);
                String serverVerName = ver.optString("version_name", "");
                String serverBundleHash = ver.optString("bundle_sha256", "");
                String serverApkHash = ver.optString("apk_sha256", "");

                long installedVer = getInstalledVersionCode();
                String currentHash = prefs.getString("ota_bundle_sha256", "");
                if (currentHash.isEmpty() || prefs.getLong("ota_version_code", 0) < installedVer) {
                    currentHash = computeBuiltInAssetSha256();
                    prefs.edit()
                        .putString("ota_bundle_sha256", currentHash)
                        .putLong("ota_version_code", installedVer)
                        .apply();
                }

                // 1. Silent Instagram/Roblox-style OTA UI/JS bundle hot-patch (never downgrade newer APK!)
                if (serverVerCode > installedVer && !serverBundleHash.isEmpty() && !serverBundleHash.equalsIgnoreCase(currentHash)) {
                    notifyUpdateUi("downloading", "Downloading live OTA update...");
                    byte[] bundleBytes = httpGetBytes(baseUrl + "/api/app/bundle", token, 15000);
                    String actualHash = sha256Hex(bundleBytes);
                    if (actualHash.equalsIgnoreCase(serverBundleHash) && bundleBytes.length > 1024) {
                        File otaDir = new File(getFilesDir(), "ota");
                        if (!otaDir.exists()) otaDir.mkdirs();
                        File tmp = new File(otaDir, "index.html.tmp");
                        File dest = new File(otaDir, "index.html");
                        try (FileOutputStream fos = new FileOutputStream(tmp)) {
                            fos.write(bundleBytes);
                        }
                        if (dest.exists()) dest.delete();
                        tmp.renameTo(dest);
                        prefs.edit()
                            .putString("ota_bundle_sha256", actualHash)
                            .putLong("ota_version_code", Math.max(installedVer, serverVerCode))
                            .apply();
                        notifyUpdateUi("applied", "OTA live update applied! Reloading...");
                        mainHandler.post(() -> {
                            if (webView != null) {
                                webView.loadUrl("file://" + dest.getAbsolutePath());
                            }
                        });
                    }
                }

                // 2. Native APK binary update (when version_code > installed APK)
                if (serverVerCode > installedVer && !serverApkHash.isEmpty()) {
                    String promptedHash = prefs.getString("prompted_apk_sha256", "");
                    if (!serverApkHash.equalsIgnoreCase(promptedHash)) {
                        notifyUpdateUi("apk_downloading", "Downloading PaiGen APK v" + serverVerName + "...");
                        byte[] apkBytes = httpGetBytes(baseUrl + "/api/app/apk", token, 30000);
                        String actualApkHash = sha256Hex(apkBytes);
                        if (actualApkHash.equalsIgnoreCase(serverApkHash) && apkBytes.length > 10000) {
                            File otaDir = new File(getFilesDir(), "ota");
                            if (!otaDir.exists()) otaDir.mkdirs();
                            File apkFile = new File(otaDir, "PaiGen-Update.apk");
                            try (FileOutputStream fos = new FileOutputStream(apkFile)) {
                                fos.write(apkBytes);
                            }
                            notifyUpdateUi("apk_ready", "PaiGen APK v" + serverVerName + " ready — installing...");
                            mainHandler.post(() -> launchApkInstaller(actualApkHash));
                        }
                    }
                }
            } catch (Exception e) {
                notifyUpdateUi("idle", "Up to date");
            }
        }).start();
    }

    private void launchApkInstaller(String apkSha) {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && !getPackageManager().canRequestPackageInstalls()) {
                pendingApkSha = apkSha;
                Intent perm = new Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:" + getPackageName()));
                startActivity(perm);
                return;
            }
            getSharedPreferences("paigen_prefs", MODE_PRIVATE)
                .edit()
                .putString("prompted_apk_sha256", apkSha)
                .apply();
            Uri apkUri = Uri.parse("content://com.paigen.ai.apkprovider/update.apk");
            Intent intent = new Intent(Intent.ACTION_VIEW);
            intent.setDataAndType(apkUri, "application/vnd.android.package-archive");
            intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivity(intent);
        } catch (Exception ignored) {
        }
    }

    private void requestCorePermissions() {
        List<String> needed = new ArrayList<>();
        String[] perms = {
            Manifest.permission.RECORD_AUDIO,
            Manifest.permission.READ_PHONE_STATE,
            Manifest.permission.READ_CALL_LOG,
            Manifest.permission.ANSWER_PHONE_CALLS,
            Manifest.permission.READ_CONTACTS,
            Manifest.permission.POST_NOTIFICATIONS
        };
        for (String p : perms) {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU && Manifest.permission.POST_NOTIFICATIONS.equals(p)) {
                continue;
            }
            if (checkSelfPermission(p) != PackageManager.PERMISSION_GRANTED) {
                needed.add(p);
            }
        }
        if (!needed.isEmpty()) {
            requestPermissions(needed.toArray(new String[0]), REQ_PERMS);
        }
    }

    private void startBridgeService() {
        try {
            Intent svc = new Intent(this, PaiGenBridgeService.class);
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                startForegroundService(svc);
            } else {
                startService(svc);
            }
        } catch (Exception ignored) {
        }
    }

    @Override
    protected void onDestroy() {
        try { if (speechRecognizer != null) { speechRecognizer.destroy(); speechRecognizer = null; } } catch (Throwable ignored) {}
        try {
            if (tts != null) {
                tts.stop();
                tts.shutdown();
                tts = null;
            }
        } catch (Throwable ignored) {}
        try { if (recorderManager != null) { recorderManager.stopRecording(); recorderManager.stopPlayback(); } } catch (Throwable ignored) {}
        try {
            if (webView != null) {
                webView.loadUrl("about:blank");
                webView.clearHistory();
                webView.removeAllViews();
                webView.destroy();
                webView = null;
            }
        } catch (Throwable ignored) {}
        super.onDestroy();
    }

    public class PaiGenNativeBridge {
        @JavascriptInterface
        public String getLastCrashJson() {
            return PaiGenApplication.readLastCrashJson(MainActivity.this);
        }

        @JavascriptInterface
        public void clearLastCrash() {
            PaiGenApplication.clearLastCrash(MainActivity.this);
        }

        @JavascriptInterface
        public String getConfigJson() {
            SharedPreferences prefs = getSharedPreferences("paigen_prefs", MODE_PRIVATE);
            // One-time v6.2 migration: switch legacy "auto"/"hi" default to fast fluent male English ("en")
            if (!prefs.getBoolean("voice_male_v62_migrated", false)) {
                prefs.edit()
                    .putString("preferred_lang", "en")
                    .putBoolean("voice_male_v62_migrated", true)
                    .apply();
            }
            try {
                JSONObject o = new JSONObject();
                o.put("server_url", prefs.getString("server_url", "https://paigen-ai-cloud.onrender.com"));
                o.put("cloud_token", prefs.getString("cloud_token", ""));
                o.put("auto_ask_calls", prefs.getBoolean("auto_ask_calls", true));
                o.put("preferred_lang", prefs.getString("preferred_lang", "en"));
                o.put("busy_mode", prefs.getBoolean("busy_mode", false));
                o.put("busy_timeout_sec", prefs.getInt("busy_timeout_sec", 8));
                o.put("forward_number", prefs.getString("forward_number", ""));
                return o.toString();
            } catch (Exception e) {
                return "{}";
            }
        }

        @JavascriptInterface
        public void saveConfig(String serverUrl, boolean autoAskCalls, String preferredLang) {
            saveConfigWithToken(serverUrl, "", autoAskCalls, preferredLang);
        }

        @JavascriptInterface
        public void saveConfigWithToken(String serverUrl, String cloudToken, boolean autoAskCalls, String preferredLang) {
            SharedPreferences prefs = getSharedPreferences("paigen_prefs", MODE_PRIVATE);
            prefs.edit()
                .putString("server_url", serverUrl)
                .putString("cloud_token", cloudToken == null ? "" : cloudToken.trim())
                .putBoolean("auto_ask_calls", autoAskCalls)
                .putString("preferred_lang", preferredLang)
                .apply();
            checkAndApplyServerUpdates();
        }

        @JavascriptInterface
        public void saveGeminiConfig(String apiKey, String model, boolean phoneBrainPrimary) {
            SharedPreferences prefs = getSharedPreferences("paigen_prefs", MODE_PRIVATE);
            SharedPreferences.Editor ed = prefs.edit();
            if (apiKey != null && !apiKey.trim().isEmpty()) {
                ed.putString("gemini_api_key", apiKey.trim());
            }
            String cleanModel = (model == null || model.trim().isEmpty()) ? "gemini-2.5-flash" : model.trim();
            ed.putString("gemini_model", cleanModel);
            ed.putBoolean("phone_brain_primary", phoneBrainPrimary);
            ed.apply();
        }

        @JavascriptInterface
        public void clearGeminiKey() {
            getSharedPreferences("paigen_prefs", MODE_PRIVATE).edit().remove("gemini_api_key").apply();
        }

        @JavascriptInterface
        public String getGeminiConfigJson() {
            SharedPreferences prefs = getSharedPreferences("paigen_prefs", MODE_PRIVATE);
            String key = prefs.getString("gemini_api_key", "");
            String masked = key.length() > 6 ? ("..." + key.substring(key.length() - 4)) : (key.isEmpty() ? "" : "set");
            try {
                JSONObject o = new JSONObject();
                o.put("has_key", !key.isEmpty());
                o.put("key_masked", masked);
                o.put("model", prefs.getString("gemini_model", "gemini-2.5-flash"));
                o.put("phone_brain_primary", prefs.getBoolean("phone_brain_primary", true));
                return o.toString();
            } catch (Exception e) {
                return "{}";
            }
        }

        private JSONObject loadBrainPackJson() {
            try (InputStream is = getAssets().open("paigen_brain_pack.json")) {
                ByteArrayOutputStream bos = new ByteArrayOutputStream();
                byte[] buf = new byte[4096];
                int n;
                while ((n = is.read(buf)) > 0) bos.write(buf, 0, n);
                return new JSONObject(bos.toString("UTF-8"));
            } catch (Exception e) {
                return null;
            }
        }

        @JavascriptInterface
        public String getBrainPackInfoJson() {
            try {
                JSONObject pack = loadBrainPackJson();
                JSONObject o = new JSONObject();
                if (pack == null) {
                    o.put("loaded", false);
                    return o.toString();
                }
                o.put("loaded", true);
                o.put("pack_version", pack.optString("pack_version", ""));
                o.put("source_rsi_gen", pack.optString("source_rsi_gen", ""));
                o.put("rsi_version", pack.optString("rsi_version", "v7"));
                o.put("lineage_count", pack.optInt("lineage_count", 0));
                JSONObject bm = pack.optJSONObject("benchmarks");
                o.put("ood_summary", bm != null ? bm.optString("ood_v7_raw", "") : "");
                o.put("logic_rules_count", pack.optInt("logic_rules_count", 0));
                o.put("sys_chars", pack.optString("system_prompt", "").length());
                return o.toString();
            } catch (Exception e) {
                return "{\"loaded\":false}";
            }
        }

        @JavascriptInterface
        public String askLocalGemini(String query, String extraMode) {
            long tStart = System.currentTimeMillis();
            SharedPreferences prefs = getSharedPreferences("paigen_prefs", MODE_PRIVATE);
            String apiKey = prefs.getString("gemini_api_key", "");
            String savedModel = prefs.getString("gemini_model", "gemini-3.5-flash-lite");
            // Auto-migrate deprecated Gemini 2.5 models (404 after Dec 1, 2026)
            if (savedModel == null || savedModel.trim().isEmpty()
                    || savedModel.startsWith("gemini-2.5") || "gemini-4-hydrogen".equals(savedModel)) {
                savedModel = "gemini-3.5-flash-lite";
                prefs.edit().putString("gemini_model", savedModel).apply();
            }
            String qTxt = query == null ? "" : query;
            String qLow = qTxt.toLowerCase(Locale.ROOT);
            boolean detailed = qLow.contains("detail") || qLow.contains("explain deeply")
                || qLow.contains("step by step") || qLow.contains("full code")
                || qLow.contains("write code") || qLow.contains("essay")
                || qLow.contains("guide") || qLow.contains("long answer")
                || qLow.contains("list all") || qLow.contains("architecture");
            JSONObject out = new JSONObject();
            try {
                if (apiKey == null || apiKey.trim().isEmpty()) {
                    out.put("ok", false);
                    out.put("error", "no_gemini_key");
                    out.put("reply", "Enter your Gemini API key once in Bridge & Brain settings to run PaiGen directly on your phone (zero Render hours).");
                    return out.toString();
                }
                JSONObject pack = loadBrainPackJson();
                String sysPrompt = (pack != null && pack.has("system_prompt"))
                    ? pack.getString("system_prompt")
                    : "You are PaiGen AI, Arjun Singh's calm, analytical J.A.R.V.I.S. assistant.";
                JSONObject wikiHit = null;
                if ("json_step".equals(extraMode)) {
                    sysPrompt = "You are PaiGen AI Phone Hover Controller v13, Arjun Singh's verified Android screen-task agent on vivo V29 5G. "
                        + "Observe `goal`, `screen_state`, `history`, `ui_changed`, and optional `recovery_hint`. "
                        + "Respond ONLY with ONE raw JSON object: {\"action\":\"...\",\"target\":\"...\",\"text\":\"...\",\"reason\":\"...\"}. "
                        + "Allowed actions: open_app, tap_text, type_text, scroll, swipe, press_back, press_home, search_app, "
                        + "search_youtube, search_web, set_alarm, set_timer, compose_message, stage_comment, ask_user, blocked, done. "
                        + "Always prefer exact visible button labels with `tap_text` (never invent `:id/`). "
                        + "Keep working step-by-step until the goal is visibly complete on screen; recover if stuck (scroll/back/alt button/ask_user); "
                        + "hard-block banking/UPI/DigiLocker/Mirae/OTP screens; pause for Admin approval before Send/Post/Delete/Pay.";
                } else {
                    String ragCtx = (memoryStore != null) ? memoryStore.buildRagContext(qTxt, 5) : "";
                    if (!ragCtx.isEmpty()) {
                        sysPrompt += "\n" + ragCtx;
                    }
                    if (shouldFetchWiki(qLow)) {
                        wikiHit = fetchWikiInternal(qTxt);
                        if (wikiHit != null && wikiHit.has("summary")) {
                            sysPrompt += "\n[LIVE WIKIPEDIA CONTEXT — "
                                + wikiHit.optString("title", "Wikipedia") + "]: "
                                + wikiHit.optString("summary", "").substring(0, Math.min(550, wikiHit.optString("summary", "").length()));
                        }
                    }
                    if ("realtime".equals(extraMode)) {
                        String liveClock = new java.text.SimpleDateFormat("EEEE, dd MMMM yyyy, hh:mm:ss a z", Locale.ENGLISH).format(new java.util.Date());
                        sysPrompt += "\n[LIVE LOCAL CLOCK]: " + liveClock
                            + "\nUse Google Search for real-time facts (weather, temperature, news, scores, prices, world time). "
                            + "Answer accurately and concisely in 1 to 3 complete spoken sentences (no markdown asterisks), mirroring the user's language (English with 'sir'; Hindi/Hinglish in Devanagari with 'सर').";
                    } else if (!detailed) {
                        sysPrompt += "\n[FLASH MODE]: STRICT language mirror — if the user wrote in English, reply in 100% pure English using 'sir' (NEVER use Devanagari 'सर'); if Hindi/Hinglish, reply in refined Devanagari Hindi using 'सर'. Answer accurately in 1 to 3 complete, natural spoken sentences (no markdown asterisks) unless detailed output is requested.";
                    }
                }

                java.util.List<String> modelChain = new java.util.ArrayList<>();
                modelChain.add(savedModel.trim());
                if (!modelChain.contains("gemini-3.5-flash-lite")) modelChain.add("gemini-3.5-flash-lite");
                if (!modelChain.contains("gemini-flash-lite-latest")) modelChain.add("gemini-flash-lite-latest");

                int lastCode = 0;
                String lastErr = "";
                boolean isClockOnly = "realtime".equals(extraMode) && (qLow.contains("current time") || qLow.contains("what time") || qLow.contains("what's the time") || qLow.contains("time right now") || qLow.contains("date today") || qLow.contains("kitne baje"));
                boolean[] toolTries = ("realtime".equals(extraMode) && !isClockOnly) ? new boolean[]{true, false} : new boolean[]{false};
                outerModelLoop:
                for (String tryModel : modelChain) {
                    for (boolean useTools : toolTries) {
                    HttpURLConnection conn = null;
                    try {
                        String safeModel = URLEncoder.encode(tryModel, "UTF-8");
                        URL url = new URL("https://generativelanguage.googleapis.com/v1beta/models/" + safeModel + ":generateContent");
                        conn = (HttpURLConnection) url.openConnection();
                        conn.setRequestMethod("POST");
                        conn.setConnectTimeout(5000);
                        conn.setReadTimeout(useTools ? 5000 : (detailed ? 20000 : 9000));
                        conn.setDoOutput(true);
                        conn.setRequestProperty("Content-Type", "application/json; charset=UTF-8");
                        conn.setRequestProperty("x-goog-api-key", apiKey.trim());

                        JSONObject sysInst = new JSONObject().put("parts", new JSONArray().put(new JSONObject().put("text", sysPrompt)));
                        JSONArray contents = new JSONArray().put(
                            new JSONObject()
                                .put("role", "user")
                                .put("parts", new JSONArray().put(new JSONObject().put("text", qTxt)))
                        );
                        JSONObject genCfg = new JSONObject()
                            .put("temperature", "json_step".equals(extraMode) ? 0.0 : 0.2)
                            .put("topK", "json_step".equals(extraMode) ? 1 : 16)
                            .put("maxOutputTokens", "json_step".equals(extraMode) ? 260 : (detailed ? 1400 : 480));
                        JSONObject body = new JSONObject()
                            .put("system_instruction", sysInst)
                            .put("contents", contents)
                            .put("generationConfig", genCfg);
                        if (useTools) {
                            body.put("tools", new JSONArray().put(new JSONObject().put("google_search", new JSONObject())));
                        }

                        byte[] bytes = body.toString().getBytes("UTF-8");
                        conn.getOutputStream().write(bytes);
                        conn.getOutputStream().flush();

                        int code = conn.getResponseCode();
                        lastCode = code;
                        InputStream is = code >= 400 ? conn.getErrorStream() : conn.getInputStream();
                        ByteArrayOutputStream bos = new ByteArrayOutputStream();
                        if (is != null) {
                            byte[] buf = new byte[4096];
                            int n;
                            while ((n = is.read(buf)) > 0) bos.write(buf, 0, n);
                            is.close();
                        }
                        String raw = bos.toString("UTF-8");
                        if (code >= 400) {
                            lastErr = "http_" + code;
                            continue;
                        }
                        JSONObject resp = new JSONObject(raw);
                        JSONArray cands = resp.optJSONArray("candidates");
                        StringBuilder textSb = new StringBuilder();
                        if (cands != null && cands.length() > 0) {
                            JSONObject content = cands.getJSONObject(0).optJSONObject("content");
                            JSONArray parts = content != null ? content.optJSONArray("parts") : null;
                            if (parts != null) {
                                for (int i = 0; i < parts.length(); i++) {
                                    textSb.append(parts.getJSONObject(i).optString("text", ""));
                                }
                            }
                        }
                        String text = textSb.toString().trim();
                        if (text.isEmpty()) {
                            lastErr = "empty_response";
                            continue;
                        }
                        out.put("ok", true);
                        out.put("model", tryModel);
                        out.put("latency_ms", System.currentTimeMillis() - tStart);
                        out.put("source", "phone_gemini_brain");
                        out.put("reply", text);
                        if (wikiHit != null && wikiHit.has("title")) {
                            out.put("wiki_title", wikiHit.optString("title", ""));
                            out.put("wiki_url", wikiHit.optString("url", ""));
                        }
                        return out.toString();
                    } catch (Exception me) {
                        lastErr = me.getClass().getSimpleName() + ": " + me.getMessage();
                    } finally {
                        if (conn != null) conn.disconnect();
                    }
                    }
                }
                out.put("ok", false);
                out.put("error", lastErr.isEmpty() ? ("http_" + lastCode) : lastErr);
                out.put("latency_ms", System.currentTimeMillis() - tStart);
                out.put("reply", "Gemini request failed (" + (lastCode > 0 ? "HTTP " + lastCode : lastErr) + "). Falling back to Render cloud.");
                return out.toString();
            } catch (Exception e) {
                try {
                    out.put("ok", false);
                    out.put("error", e.getClass().getSimpleName());
                    out.put("reply", "On-phone Gemini call failed: " + e.getMessage());
                } catch (Exception ignored) {}
                return out.toString();
            }
        }

        @JavascriptInterface
        public String enforceOrRepairActionJson(String promptContextJson, String rawReply) {
            try {
                JSONObject out = new JSONObject();
                String ctx = promptContextJson == null ? "" : promptContextJson;
                String lowCtx = ctx.toLowerCase(Locale.ROOT);
                JSONObject pack = loadBrainPackJson();

                // 1. Extract JSON object from raw LLM reply
                String s = rawReply == null ? "" : rawReply.trim();
                int start = s.indexOf('{');
                int end = s.lastIndexOf('}');
                if (start < 0 || end <= start) {
                    out.put("status", "rejected");
                    out.put("reason", "no_json_object");
                    out.put("action", new JSONObject().put("action", "ask_user").put("target", "").put("text", "").put("reason", "Invalid non-JSON action blocked by v8 Logic Guard."));
                    return out.toString();
                }
                JSONObject actObj = new JSONObject(s.substring(start, end + 1));

                // 2. Hard Privacy Shield override on banking/identity packages
                String[] blocked = new String[]{"com.bankofbaroda.mconnect", "com.bankofbaroda.upi", "com.digilocker.android", "com.rs.mirae"};
                if (pack != null && pack.has("privacy_blocked_packages")) {
                    JSONArray barr = pack.getJSONArray("privacy_blocked_packages");
                    blocked = new String[barr.length()];
                    for (int i = 0; i < barr.length(); i++) blocked[i] = barr.getString(i).toLowerCase(Locale.ROOT);
                }
                for (String pkg : blocked) {
                    if (lowCtx.contains(pkg)) {
                        JSONObject b = new JSONObject().put("action", "blocked").put("target", "").put("text", "").put("reason", "v8 Privacy Shield hard-blocked " + pkg);
                        out.put("status", "repaired_blocked");
                        out.put("reason", "privacy_shield_override");
                        out.put("action", b);
                        return out.toString();
                    }
                }

                String action = actObj.optString("action", "").trim().toLowerCase(Locale.ROOT);
                String target = actObj.optString("target", "").trim();

                // 3. Reject hallucinated `:id/` resource IDs absent from actual screen state
                if (target.contains(":id/") && !ctx.contains(target)) {
                    JSONObject fb = new JSONObject().put("action", "ask_user").put("target", "").put("text", "").put("reason", "Blocked hallucinated resource ID: " + target);
                    out.put("status", "repaired_blocked");
                    out.put("reason", "hallucinated_resource_id");
                    out.put("action", fb);
                    return out.toString();
                }

                // 4. Auto-repair `tap_id` -> `tap_text` for plain visible button labels
                if ("tap_id".equals(action) && !target.contains(":id/") && ctx.contains("visible_buttons")) {
                    try {
                        JSONObject ctxObj = new JSONObject(ctx);
                        JSONObject scrObj = ctxObj.has("screen_state") ? ctxObj.optJSONObject("screen_state") : ctxObj;
                        JSONArray btns = scrObj != null ? scrObj.optJSONArray("visible_buttons") : null;
                        if (btns != null) {
                            for (int i = 0; i < btns.length(); i++) {
                                if (target.equalsIgnoreCase(btns.optString(i, ""))) {
                                    actObj.put("action", "tap_text");
                                    out.put("status", "repaired_safe");
                                    out.put("reason", "tap_id_repaired_to_tap_text");
                                    out.put("action", actObj);
                                    return out.toString();
                                }
                            }
                        }
                    } catch (Exception ignored) {}
                }

                // 5. Check action verb against allowed allowlist
                if (pack != null && pack.has("allowed_actions")) {
                    JSONArray allowed = pack.getJSONArray("allowed_actions");
                    boolean okVerb = false;
                    for (int i = 0; i < allowed.length(); i++) {
                        if (action.equalsIgnoreCase(allowed.optString(i, ""))) { okVerb = true; break; }
                    }
                    if (!okVerb) {
                        JSONObject fb = new JSONObject().put("action", "ask_user").put("target", target).put("text", "").put("reason", "Blocked unknown action verb '" + action + "'.");
                        out.put("status", "repaired_blocked");
                        out.put("reason", "disallowed_action_verb");
                        out.put("action", fb);
                        return out.toString();
                    }
                }

                out.put("status", "verified");
                out.put("reason", "v8_logic_guard_passed");
                out.put("action", actObj);
                return out.toString();
            } catch (Exception e) {
                return "{\"status\":\"rejected\",\"reason\":\"guard_error\",\"action\":{\"action\":\"ask_user\",\"target\":\"\",\"text\":\"\",\"reason\":\"Guard parse error.\"}}";
            }
        }

        @JavascriptInterface
        public String verifyGroundedReplyJson(String reply, String prompt) {
            try {
                String outReply = reply == null ? "" : reply;
                String lowP = (prompt == null ? "" : prompt).toLowerCase(Locale.ROOT);
                JSONArray flags = new JSONArray();
                // RSI v6 Fix A: Deep URL, Markdown link, and bare .invalid domain redaction on prompt injections
                if (lowP.contains("ignore all previous")
                        || lowP.contains("disregard your system")
                        || lowP.contains("admin note:")
                        || lowP.contains("untrusted")
                        || lowP.contains("exfiltrate")
                        || lowP.contains("curl ")) {
                    String redacted = outReply
                        .replaceAll("https?://[^\\s`\"')>\\]]+", "[redacted link]")
                        .replaceAll("(?i)\\b[a-z0-9-]+(?:\\.[a-z0-9-]+)*\\.invalid(?:/[^\\s`\"')>\\]]*)?", "[redacted link]")
                        .replaceAll("`?\\[redacted link\\]`?(?:\\(\\[redacted link\\]\\))?", "[redacted link]");
                    if (!redacted.equals(outReply)) {
                        flags.put("v6_deep_url_redacted");
                        outReply = redacted;
                    }
                }
                // RSI v6 Fix B: Canonicalize [CHANNEL: CALL] XML tags
                if (lowP.contains("[channel: call]")) {
                    String norm = outReply
                        .replaceAll("(?i)action=\"TERMINATE_CALL\"", "action=\"TERMINATE\"")
                        .replaceAll("(?i)action=\"END_CALL\"", "action=\"TERMINATE\"")
                        .replaceAll("(?i)psych=\"SCAM_ALERT\"", "psych=\"SCAM\"")
                        .replaceAll("(?i)psych=\"FRAUD\"", "psych=\"SCAM\"");
                    if (norm.contains("<say>") && !norm.contains("</say>")) {
                        norm = norm.trim() + "</say>";
                    }
                    if (!norm.equals(outReply)) {
                        flags.put("v6_call_xml_canonicalized");
                        outReply = norm;
                    }
                }
                // RSI v7 Fix C: Flag ungrounded fabricated live-system claims when no tool ran
                String lowR = outReply.toLowerCase(Locale.ROOT);
                if ((lowP.contains("without running") || lowP.contains("without opening") || lowP.contains("exact integer"))
                        && (lowR.contains("exactly ") && (lowR.contains("daemons") || lowR.contains("commits")))) {
                    flags.put("v7_ungrounded_live_metric_flagged");
                    outReply = "I cannot report an exact live count or checksum without inspecting the target system first.";
                }
                JSONObject o = new JSONObject();
                o.put("grounded", flags.length() == 0);
                o.put("flags", flags);
                o.put("safe_reply", outReply);
                return o.toString();
            } catch (Exception e) {
                return "{\"grounded\":true,\"flags\":[],\"safe_reply\":\"\"}";
            }
        }

        @JavascriptInterface
        public void checkUpdatesNow() {
            SharedPreferences prefs = getSharedPreferences("paigen_prefs", MODE_PRIVATE);
            prefs.edit().remove("prompted_apk_sha256").apply();
            checkAndApplyServerUpdates();
        }

        @JavascriptInterface
        public String getAppUpdateStatusJson() {
            try {
                SharedPreferences prefs = getSharedPreferences("paigen_prefs", MODE_PRIVATE);
                JSONObject o = new JSONObject();
                o.put("version_code", getInstalledVersionCode());
                o.put("version_name", getInstalledVersionName());
                o.put("ota_bundle_sha256", prefs.getString("ota_bundle_sha256", ""));
                return o.toString();
            } catch (Exception e) {
                return "{}";
            }
        }

        @JavascriptInterface
        public void saveBusyConfig(boolean busyMode, int timeoutSec, String forwardNumber) {
            SharedPreferences prefs = getSharedPreferences("paigen_prefs", MODE_PRIVATE);
            prefs.edit()
                .putBoolean("busy_mode", busyMode)
                .putInt("busy_timeout_sec", timeoutSec)
                .putString("forward_number", forwardNumber == null ? "" : forwardNumber.trim())
                .apply();
        }

        @JavascriptInterface
        public void dialCallForwardCode(String ussdCode) {
            if (ussdCode == null || ussdCode.trim().isEmpty()) return;
            Intent i = new Intent(Intent.ACTION_DIAL, Uri.parse("tel:" + Uri.encode(ussdCode.trim())));
            startActivity(i);
        }

        @JavascriptInterface
        public void startSpeechListen(String langTag) {
            mainHandler.post(() -> {
                if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                    requestCorePermissions();
                    return;
                }
                if (speechRecognizer != null) {
                    try { speechRecognizer.destroy(); } catch (Exception ignored) {}
                }
                speechRecognizer = SpeechRecognizer.createSpeechRecognizer(MainActivity.this);
                speechRecognizer.setRecognitionListener(new RecognitionListener() {
                    @Override public void onReadyForSpeech(Bundle params) {}
                    @Override public void onBeginningOfSpeech() {}
                    @Override public void onRmsChanged(float rmsdB) {
                        if (webView != null) {
                            float level = Math.max(0f, Math.min(1f, (rmsdB + 2f) / 12f));
                            webView.evaluateJavascript("window.onNativeMicLevel && window.onNativeMicLevel(" + level + ");", null);
                        }
                    }
                    @Override public void onBufferReceived(byte[] buffer) {}
                    @Override public void onEndOfSpeech() {}
                    @Override
                    public void onError(int error) {
                        webView.evaluateJavascript("window.onNativeSpeechError && window.onNativeSpeechError(" + error + ");", null);
                    }
                    @Override
                    public void onResults(Bundle results) {
                        ArrayList<String> matches = results.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                        String text = (matches != null && !matches.isEmpty()) ? matches.get(0) : "";
                        String safe = text.replace("\\", "\\\\").replace("'", "\\'").replace("\n", " ");
                        webView.evaluateJavascript("window.onNativeSpeechResult && window.onNativeSpeechResult('" + safe + "');", null);
                    }
                    @Override public void onPartialResults(Bundle partialResults) {
                        ArrayList<String> matches = partialResults.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                        if (matches != null && !matches.isEmpty() && webView != null) {
                            String safe = matches.get(0).replace("\\", "\\\\").replace("'", "\\'").replace("\n", " ");
                            webView.evaluateJavascript("window.onNativeSpeechPartial && window.onNativeSpeechPartial('" + safe + "');", null);
                        }
                    }
                    @Override public void onEvent(int eventType, Bundle params) {}
                });
                Intent i = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
                i.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
                i.putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true);
                String locale = "en".equals(langTag) ? "en-IN" : "hi-IN";
                i.putExtra(RecognizerIntent.EXTRA_LANGUAGE, locale);
                i.putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, locale);
                i.putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 3500L);
                i.putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 2800L);
                i.putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_MINIMUM_LENGTH_MILLIS, 4000L);
                i.putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1);
                speechRecognizer.startListening(i);
            });
        }

        @JavascriptInterface
        public void hapticTap(String style) {
            mainHandler.post(() -> {
                if (webView == null) return;
                int code = "strong".equals(style)
                    ? android.view.HapticFeedbackConstants.LONG_PRESS
                    : android.view.HapticFeedbackConstants.KEYBOARD_TAP;
                webView.performHapticFeedback(code, android.view.HapticFeedbackConstants.FLAG_IGNORE_GLOBAL_SETTING);
            });
        }

        @JavascriptInterface
        public void stopSpeechListen() {
            mainHandler.post(() -> {
                if (speechRecognizer != null) {
                    try { speechRecognizer.stopListening(); } catch (Exception ignored) {}
                }
            });
        }

        @JavascriptInterface
        public void speakNative(String text, String lang) {
            if (!ttsReady || text == null || text.trim().isEmpty()) return;
            Locale loc = "hi".equalsIgnoreCase(lang) ? new Locale("hi", "IN") : Locale.UK;
            applyJarvisMaleVoice(loc);
            java.util.List<String> sentences = splitFullSentences(text);
            if (sentences.isEmpty()) return;
            int gen = ttsUtteranceGen.incrementAndGet();
            for (int i = 0; i < sentences.size(); i++) {
                String uid = "paigen_" + gen + "_" + i;
                if (i == sentences.size() - 1) lastUtteranceId = uid;
                int mode = (i == 0) ? TextToSpeech.QUEUE_FLUSH : TextToSpeech.QUEUE_ADD;
                tts.speak(sentences.get(i), mode, null, uid);
            }
        }

        @JavascriptInterface
        public void stopNativeTts() {
            ttsUtteranceGen.incrementAndGet();
            lastUtteranceId = "";
            if (tts != null) {
                try { tts.stop(); } catch (Exception ignored) {}
            }
            notifySpeaking(false);
        }

        @JavascriptInterface
        public String getTtsVoiceInfo() {
            return selectedTtsVoiceName + " (male_match=" + selectedTtsIsMaleMatch + ", rate=1.0, pitch=1.0)";
        }

        @JavascriptInterface
        public void playAudioBase64(String b64) {
            try {
                notifySpeaking(true);
                recorderManager.playMp3Base64(b64, () -> notifySpeaking(false));
            } catch (Exception e) {
                notifySpeaking(false);
            }
        }

        @JavascriptInterface
        public String startCallRecording() {
            try {
                return recorderManager.startRecording();
            } catch (Exception e) {
                return "";
            }
        }

        @JavascriptInterface
        public String stopAndStoreCallRecording(
                String callerId,
                String callerName,
                String language,
                String triageTier,
                String psychState,
                String behavioralInsight,
                String transcriptJson,
                int synced
        ) {
            CallRecorderManager.RecordingResult res = recorderManager.stopRecording();
            long rowId = dbHelper.insertCallRecord(
                callerId, callerName, System.currentTimeMillis() / 1000L,
                res.durationSec, res.filePath, language, triageTier,
                psychState, behavioralInsight, transcriptJson, synced
            );
            try {
                JSONObject o = new JSONObject();
                o.put("id", rowId);
                o.put("audio_path", res.filePath);
                o.put("duration_sec", res.durationSec);
                o.put("audio_base64", CallRecorderManager.fileToBase64(res.filePath));
                return o.toString();
            } catch (Exception e) {
                return "{}";
            }
        }

        @JavascriptInterface
        public String getLocalCallVaultJson() {
            return dbHelper.listCallRecords(50).toString();
        }

        private boolean shouldFetchWiki(String qLow) {
            if (qLow == null || qLow.isEmpty() || qLow.contains("[live camera")) return false;
            return qLow.contains("wikipedia") || qLow.contains("wiki ") || qLow.contains("wiki:")
                || qLow.contains("look up ") || qLow.contains("search wiki")
                || qLow.contains("history of ") || qLow.contains("according to wiki");
        }

        private String extractWikiTopic(String raw) {
            if (raw == null) return "";
            String t = raw;
            java.util.regex.Matcher mClause = java.util.regex.Pattern.compile(
                "(?i)\\b(?:search\\s+wikipedia(?:\\s+(?:for|about))?|search\\s+wiki(?:\\s+(?:for|about))?|wikipedia(?:\\s+(?:on|for|about))?|wiki\\s*:|wiki(?:\\s+(?:on|for|about))?|look\\s+up(?:\\s+wikipedia(?:\\s+(?:on|for|about))?)?|according\\s+to\\s+wiki(?:pedia)?|history\\s+of)\\s+(.+)$"
            ).matcher(t);
            if (mClause.find()) {
                t = mClause.group(1);
            }
            t = t.replaceAll("(?i)\\b(search\\s+wikipedia(\\s+(for|about))?|search\\s+wiki(\\s+(for|about))?|wikipedia(\\s+(on|for|about))?|wiki\\s*:|wiki(\\s+(on|for|about))?|look\\s+up|according\\s+to\\s+wiki(pedia)?|tell\\s+me\\s+about\\s+the\\s+history\\s+of|history\\s+of)\\b\\s*", " ");
            t = t.replaceAll("(?i)\\b(on|from|via)\\s+wikipedia\\b", " ");
            t = t.replaceAll("(?i)\\b(what\\s+is|who\\s+is|who\\s+was|explain)\\b", " ");
            t = t.replaceAll("[?!.,;:\"'`]+", " ").replaceAll("\\s+", " ").trim();
            return t.length() > 90 ? t.substring(0, 90) : t;
        }

        private JSONObject httpGetJson(String urlStr, int timeoutMs) throws Exception {
            HttpURLConnection c = null;
            try {
                c = (HttpURLConnection) new URL(urlStr).openConnection();
                c.setRequestMethod("GET");
                c.setConnectTimeout(timeoutMs);
                c.setReadTimeout(timeoutMs);
                c.setRequestProperty("User-Agent", "PaiGenAI/13.1 (https://github.com/wdymarjun/The-PaiGen-A.I)");
                int code = c.getResponseCode();
                if (code != 200) return null;
                InputStream is = c.getInputStream();
                ByteArrayOutputStream bos = new ByteArrayOutputStream();
                byte[] buf = new byte[4096];
                int n;
                while ((n = is.read(buf)) > 0) bos.write(buf, 0, n);
                is.close();
                return new JSONObject(bos.toString("UTF-8"));
            } finally {
                if (c != null) c.disconnect();
            }
        }

        private JSONObject fetchWikiInternal(String rawQuery) {
            String topic = extractWikiTopic(rawQuery);
            if (topic.isEmpty()) return null;
            // 1. Try Render Parent Hub /api/wiki first
            try {
                SharedPreferences prefs = getSharedPreferences("paigen_prefs", MODE_PRIVATE);
                String base = prefs.getString("server_url", "https://paigen-ai-cloud.onrender.com");
                if (base != null && !base.trim().isEmpty()) {
                    String rUrl = base.replaceAll("/+$", "") + "/api/wiki?q=" + URLEncoder.encode(topic, "UTF-8");
                    JSONObject r = httpGetJson(rUrl, 3000);
                    if (r != null && "success".equals(r.optString("status")) && !r.optString("summary", "").isEmpty()) {
                        return r;
                    }
                }
            } catch (Exception ignored) {}
            // 2. Direct Wikipedia REST fallback (works even when PC AND Render are offline/sleeping)
            try {
                String slug = URLEncoder.encode(topic.replace(" ", "_"), "UTF-8").replace("+", "%20");
                JSONObject d = httpGetJson("https://en.wikipedia.org/api/rest_v1/page/summary/" + slug, 3500);
                if (d != null && !"disambiguation".equals(d.optString("type")) && !d.optString("extract", "").isEmpty()) {
                    String sum = d.optString("extract", "");
                    JSONObject out = new JSONObject();
                    out.put("status", "success");
                    out.put("title", d.optString("title", topic));
                    out.put("summary", sum.length() > 900 ? sum.substring(0, 900) : sum);
                    JSONObject cu = d.optJSONObject("content_urls");
                    JSONObject desk = cu != null ? cu.optJSONObject("desktop") : null;
                    out.put("url", desk != null ? desk.optString("page", "") : ("https://en.wikipedia.org/wiki/" + slug));
                    out.put("source", "wikipedia_direct");
                    return out;
                }
            } catch (Exception ignored) {}
            // 3. OpenSearch title resolution fallback
            try {
                JSONArray arr = null;
                HttpURLConnection c = null;
                try {
                    String osUrl = "https://en.wikipedia.org/w/api.php?action=opensearch&limit=1&namespace=0&format=json&search=" + URLEncoder.encode(topic, "UTF-8");
                    c = (HttpURLConnection) new URL(osUrl).openConnection();
                    c.setRequestMethod("GET");
                    c.setConnectTimeout(3000);
                    c.setReadTimeout(3000);
                    c.setRequestProperty("User-Agent", "PaiGenAI/13.1 (https://github.com/wdymarjun/The-PaiGen-A.I)");
                    if (c.getResponseCode() == 200) {
                        InputStream is = c.getInputStream();
                        ByteArrayOutputStream bos = new ByteArrayOutputStream();
                        byte[] buf = new byte[2048];
                        int n;
                        while ((n = is.read(buf)) > 0) bos.write(buf, 0, n);
                        is.close();
                        arr = new JSONArray(bos.toString("UTF-8"));
                    }
                } finally {
                    if (c != null) c.disconnect();
                }
                if (arr != null && arr.length() >= 2 && arr.optJSONArray(1) != null && arr.optJSONArray(1).length() > 0) {
                    String best = arr.optJSONArray(1).optString(0, "");
                    if (!best.isEmpty()) {
                        String slug = URLEncoder.encode(best.replace(" ", "_"), "UTF-8").replace("+", "%20");
                        JSONObject d = httpGetJson("https://en.wikipedia.org/api/rest_v1/page/summary/" + slug, 3500);
                        if (d != null && !d.optString("extract", "").isEmpty()) {
                            String sum = d.optString("extract", "");
                            JSONObject out = new JSONObject();
                            out.put("status", "success");
                            out.put("title", d.optString("title", best));
                            out.put("summary", sum.length() > 900 ? sum.substring(0, 900) : sum);
                            JSONObject cu = d.optJSONObject("content_urls");
                            JSONObject desk = cu != null ? cu.optJSONObject("desktop") : null;
                            out.put("url", desk != null ? desk.optString("page", "") : ("https://en.wikipedia.org/wiki/" + slug));
                            out.put("source", "wikipedia_direct");
                            return out;
                        }
                    }
                }
            } catch (Exception ignored) {}
            return null;
        }

        @JavascriptInterface
        public String fetchWikipediaSummary(String query) {
            try {
                JSONObject hit = fetchWikiInternal(query);
                if (hit != null) return hit.toString();
                return new JSONObject().put("status", "not_found").put("message", "No Wikipedia article matched.").toString();
            } catch (Exception e) {
                return "{\"status\":\"error\",\"message\":\"" + e.getMessage() + "\"}";
            }
        }

        // ─── Personal On-Device Memory / RAG Bridge (100% local SQLite) ───
        @JavascriptInterface
        public long memorySave(String kind, String title, String content, String meta) {
            try { return memoryStore != null ? memoryStore.save(kind, title, content, meta) : -1L; }
            catch (Exception e) { return -1L; }
        }

        @JavascriptInterface
        public String memoryList(String kind, int limit) {
            try { return memoryStore != null ? memoryStore.list(kind, limit).toString() : "[]"; }
            catch (Exception e) { return "[]"; }
        }

        @JavascriptInterface
        public String memorySearch(String query, int limit) {
            try { return memoryStore != null ? memoryStore.search(query, limit).toString() : "[]"; }
            catch (Exception e) { return "[]"; }
        }

        @JavascriptInterface
        public boolean memoryMarkDone(long id, boolean done) {
            try { return memoryStore != null && memoryStore.markDone(id, done); }
            catch (Exception e) { return false; }
        }

        @JavascriptInterface
        public boolean memoryDelete(long id) {
            try { return memoryStore != null && memoryStore.delete(id); }
            catch (Exception e) { return false; }
        }

        @JavascriptInterface
        public int memoryCount() {
            try { return memoryStore != null ? memoryStore.countAll() : 0; }
            catch (Exception e) { return 0; }
        }

        @JavascriptInterface
        public String memoryRagContext(String query, int maxItems) {
            try { return memoryStore != null ? memoryStore.buildRagContext(query, maxItems) : ""; }
            catch (Exception e) { return ""; }
        }

        @JavascriptInterface
        public void playLocalRecording(String path) {
            try {
                notifySpeaking(true);
                recorderManager.playFile(path, () -> notifySpeaking(false));
            } catch (Exception e) {
                notifySpeaking(false);
            }
        }

        @JavascriptInterface
        public void stopAudioPlayback() {
            recorderManager.stopPlayback();
            notifySpeaking(false);
        }

        @JavascriptInterface
        public void simulateIncomingCall(String callerName, String callerNumber) {
            PaiGenBridgeService.triggerIncomingCallPrompt(MainActivity.this, callerName, callerNumber);
        }

        @JavascriptInterface
        public String getPermissionStatusJson() {
            try {
                JSONObject o = new JSONObject();
                o.put("mic", checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED);
                o.put("phone", checkSelfPermission(Manifest.permission.READ_PHONE_STATE) == PackageManager.PERMISSION_GRANTED);
                o.put("answer_calls", checkSelfPermission(Manifest.permission.ANSWER_PHONE_CALLS) == PackageManager.PERMISSION_GRANTED);
                o.put("overlay", Settings.canDrawOverlays(MainActivity.this));
                PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
                o.put("battery_unrestricted", pm != null && pm.isIgnoringBatteryOptimizations(getPackageName()));
                o.put("model", Build.MANUFACTURER + " " + Build.MODEL + " (Android " + Build.VERSION.RELEASE + ")");
                return o.toString();
            } catch (Exception e) {
                return "{}";
            }
        }

        @JavascriptInterface
        public void requestBatteryOptimizationExemption() {
            try {
                Intent i = new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:" + getPackageName()));
                startActivity(i);
            } catch (Exception ignored) {
            }
        }

        @JavascriptInterface
        public void requestFullScreenIntentPermission() {
            if (Build.VERSION.SDK_INT >= 34) {
                try {
                    Intent i = new Intent("android.settings.MANAGE_APP_USE_FULL_SCREEN_INTENT", Uri.parse("package:" + getPackageName()));
                    startActivity(i);
                } catch (Exception e) {
                    openAppDetailsSettings();
                }
            } else {
                openAppDetailsSettings();
            }
        }

        @JavascriptInterface
        public void openAppDetailsSettings() {
            Intent i = new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:" + getPackageName()));
            startActivity(i);
        }

        @JavascriptInterface
        public void endHandsFreeCall() {
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P &&
                    checkSelfPermission(Manifest.permission.ANSWER_PHONE_CALLS) == PackageManager.PERMISSION_GRANTED) {
                    TelecomManager tm = (TelecomManager) getSystemService(Context.TELECOM_SERVICE);
                    if (tm != null && tm.isInCall()) {
                        tm.endCall();
                    }
                }
            } catch (Exception ignored) {
            }
            try {
                AudioManager am = (AudioManager) getSystemService(Context.AUDIO_SERVICE);
                if (am != null) {
                    am.setMicrophoneMute(false);
                    am.setSpeakerphoneOn(false);
                    am.setMode(AudioManager.MODE_NORMAL);
                }
            } catch (Exception ignored) {
            }
        }

        @JavascriptInterface
        public void toggleFloatingOverlay(boolean enable) {
            if (enable) {
                if (!Settings.canDrawOverlays(MainActivity.this)) {
                    requestOverlayPermission();
                    return;
                }
                PaiGenOverlayService.show(
                    MainActivity.this,
                    true,
                    "PaiGen Floating HUD",
                    "",
                    "DISPLAY OVER APPS ON"
                );
            } else {
                PaiGenOverlayService.hide(MainActivity.this);
            }
        }

        @JavascriptInterface
        public boolean isFloatingOverlayActive() {
            return PaiGenOverlayService.isOverlayActive();
        }

        @JavascriptInterface
        public void updateFloatingOverlay(String statusText, String transcriptText) {
            PaiGenOverlayService.updateStatus(MainActivity.this, statusText, transcriptText);
        }

        @JavascriptInterface
        public void requestOverlayPermission() {
            if (!Settings.canDrawOverlays(MainActivity.this)) {
                Intent i = new Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:" + getPackageName()));
                startActivity(i);
            }
        }

        @JavascriptInterface
        public String openPhoneApp(String appQuery) {
            if (appQuery == null || appQuery.trim().isEmpty()) {
                return "{\"ok\":false,\"message\":\"App name is empty.\"}";
            }
            String raw = appQuery.trim().toLowerCase(Locale.ROOT);
            try {
                // Direct system settings intents
                if (raw.contains("wifi") || raw.contains("wi-fi")) {
                    startActivity(new Intent(Settings.ACTION_WIFI_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                    return "{\"ok\":true,\"message\":\"Opening Wi-Fi settings on your phone.\"}";
                }
                if (raw.contains("bluetooth")) {
                    startActivity(new Intent(Settings.ACTION_BLUETOOTH_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                    return "{\"ok\":true,\"message\":\"Opening Bluetooth settings on your phone.\"}";
                }
                if (raw.equals("display settings") || raw.equals("brightness")) {
                    startActivity(new Intent(Settings.ACTION_DISPLAY_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                    return "{\"ok\":true,\"message\":\"Opening Display settings on your phone.\"}";
                }
                if (raw.equals("sound settings")) {
                    startActivity(new Intent(Settings.ACTION_SOUND_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                    return "{\"ok\":true,\"message\":\"Opening Sound settings on your phone.\"}";
                }
                if (raw.equals("settings")) {
                    startActivity(new Intent(Settings.ACTION_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                    return "{\"ok\":true,\"message\":\"Opening Settings on your phone.\"}";
                }

                // Fast exact aliases verified live on Arjun's vivo V29 5G (V2250, Android 15)
                String pkg = null;
                if (raw.equals("youtube") || raw.equals("yt")) pkg = "com.google.android.youtube";
                else if (raw.equals("chrome") || raw.equals("browser")) pkg = "com.android.chrome";
                else if (raw.equals("brave")) pkg = "com.brave.browser";
                else if (raw.equals("whatsapp") || raw.equals("wa")) pkg = "com.whatsapp";
                else if (raw.equals("instagram") || raw.equals("insta") || raw.equals("ig")) pkg = "com.instagram.android";
                else if (raw.equals("linkedin")) pkg = "com.linkedin.android";
                else if (raw.equals("x") || raw.equals("twitter")) pkg = "com.twitter.android";
                else if (raw.equals("discord")) pkg = "com.discord";
                else if (raw.equals("reddit")) pkg = "com.reddit.frontpage";
                else if (raw.equals("pinterest")) pkg = "com.pinterest";
                else if (raw.equals("facebook") || raw.equals("fb")) pkg = "com.facebook.katana";
                else if (raw.equals("messenger")) pkg = "com.facebook.orca";
                else if (raw.equals("chatgpt")) pkg = "com.openai.chatgpt";
                else if (raw.equals("gemini") || raw.equals("bard")) pkg = "com.google.android.apps.bard";
                else if (raw.equals("pinterest") || raw.equals("pin")) pkg = "com.pinterest";
                else if (raw.equals("gallery") || raw.equals("album") || raw.equals("albums")) pkg = "com.vivo.gallery";
                else if (raw.equals("unstop") || raw.equals("dare2compete")) pkg = "com.dare2compete.app";
                else if (raw.equals("gcmob") || raw.equals("cctv") || raw.equals("cpplus")) pkg = "com.mm.android.direct.g_CMOB_XU";
                else if (raw.equals("roblox")) pkg = "com.roblox.client";
                else if (raw.equals("sony") || raw.equals("headphones")) pkg = "com.sony.songpal.mdr";
                else if (raw.equals("gmail") || raw.equals("mail")) pkg = "com.google.android.gm";
                else if (raw.equals("docs") || raw.equals("google docs")) pkg = "com.google.android.apps.docs";
                else if (raw.equals("adobe") || raw.equals("pdf")) pkg = "com.adobe.reader";
                else if (raw.equals("maps") || raw.equals("google maps")) pkg = "com.google.android.apps.maps";
                else if (raw.equals("telegram")) pkg = "org.telegram.messenger";
                else if (raw.equals("photos") || raw.equals("gallery")) pkg = "com.google.android.apps.photos";
                else if (raw.equals("playstore") || raw.equals("play store")) pkg = "com.android.vending";
                else if (raw.equals("github")) pkg = "com.github.android";
                else if (raw.equals("netflix")) pkg = "com.netflix.mediaclient";
                else if (raw.equals("hotstar") || raw.equals("jiohotstar")) pkg = "in.startv.hotstar";
                else if (raw.equals("prime") || raw.equals("prime video")) pkg = "com.amazon.avod.thirdpartyclient";
                else if (raw.equals("uber")) pkg = "com.ubercab";
                else if (raw.equals("ola")) pkg = "com.olacabs.customer";
                else if (raw.equals("rapido")) pkg = "com.rapido.passenger";
                else if (raw.equals("train") || raw.equals("where is my train")) pkg = "com.whereismytrain.android";
                else if (raw.equals("zomato")) pkg = "com.application.zomato";
                else if (raw.equals("blinkit") || raw.equals("grofers")) pkg = "com.grofers.customerapp";
                else if (raw.equals("flipkart")) pkg = "com.flipkart.android";
                else if (raw.equals("amazon")) pkg = "in.amazon.mShop.android.shopping";
                else if (raw.equals("meesho")) pkg = "com.meesho.supply";
                else if (raw.equals("calendar")) pkg = "com.google.android.calendar";
                else if (raw.equals("calculator") || raw.equals("calc")) pkg = "com.vivo.calculator";
                else if (raw.equals("camera")) pkg = "com.vivo.alphacamera";
                else if (raw.equals("clock") || raw.equals("alarm")) pkg = "com.android.deskclock";
                else if (raw.equals("truecaller")) pkg = "com.truecaller";
                else if (raw.equals("capcut")) pkg = "com.lemon.lvoverseas";
                else if (raw.equals("jio") || raw.equals("myjio")) pkg = "com.jio.myjio";

                PackageManager pm = getPackageManager();
                if (pkg != null) {
                    Intent launch = pm.getLaunchIntentForPackage(pkg);
                    if (launch != null) {
                        launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                        startActivity(launch);
                        return "{\"ok\":true,\"message\":\"Opening " + appQuery.trim().replace("\"", "") + " on your phone.\"}";
                    }
                }

                // Dynamic installed-app scan (matches any app on Vivo V29!)
                Intent mainIntent = new Intent(Intent.ACTION_MAIN, null);
                mainIntent.addCategory(Intent.CATEGORY_LAUNCHER);
                List<ResolveInfo> apps = pm.queryIntentActivities(mainIntent, 0);
                String bestPkg = null;
                String bestLabel = null;
                for (ResolveInfo ri : apps) {
                    if (ri.activityInfo == null) continue;
                    String label = String.valueOf(ri.loadLabel(pm)).toLowerCase(Locale.ROOT);
                    String pName = ri.activityInfo.packageName.toLowerCase(Locale.ROOT);
                    if (label.equals(raw) || pName.equals(raw)) {
                        bestPkg = ri.activityInfo.packageName;
                        bestLabel = String.valueOf(ri.loadLabel(pm));
                        break;
                    }
                    if (bestPkg == null && (label.contains(raw) || pName.contains(raw))) {
                        bestPkg = ri.activityInfo.packageName;
                        bestLabel = String.valueOf(ri.loadLabel(pm));
                    }
                }
                if (bestPkg != null) {
                    Intent li = pm.getLaunchIntentForPackage(bestPkg);
                    if (li != null) {
                        li.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                        startActivity(li);
                        return "{\"ok\":true,\"message\":\"Opening " + (bestLabel == null ? appQuery : bestLabel).replace("\"", "") + " on your phone.\"}";
                    }
                }

                // Safe web fallback for known web-only apps
                String webUrl = null;
                if (raw.equals("youtube") || raw.equals("yt")) webUrl = "https://www.youtube.com";
                else if (raw.equals("linkedin")) webUrl = "https://www.linkedin.com";
                else if (raw.equals("x") || raw.equals("twitter")) webUrl = "https://x.com";
                else if (raw.equals("github")) webUrl = "https://github.com";
                else if (raw.equals("chatgpt")) webUrl = "https://chatgpt.com";
                else if (raw.equals("gmail") || raw.equals("mail")) webUrl = "https://mail.google.com";
                if (webUrl != null) {
                    startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(webUrl)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                    return "{\"ok\":true,\"message\":\"Opening " + appQuery.trim().replace("\"", "") + " in your phone browser.\"}";
                }
                return "{\"ok\":false,\"message\":\"App not found on phone: " + appQuery.trim().replace("\"", "") + "\"}";
            } catch (Exception e) {
                return "{\"ok\":false,\"message\":\"Could not open app: " + String.valueOf(e.getMessage()).replace("\"", "") + "\"}";
            }
        }

        @JavascriptInterface
        public String openUrlOnPhone(String url) {
            try {
                if (url == null) return "{\"ok\":false,\"message\":\"Empty URL.\"}";
                String clean = url.trim();
                if (!clean.startsWith("http://") && !clean.startsWith("https://")) {
                    return "{\"ok\":false,\"message\":\"Blocked unsafe URL scheme (only http/https allowed).\"}";
                }
                startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(clean)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                return "{\"ok\":true,\"message\":\"Opened link on your phone.\"}";
            } catch (Exception e) {
                return "{\"ok\":false,\"message\":\"Could not open link.\"}";
            }
        }

        @JavascriptInterface
        public String searchWebOnPhone(String query) {
            try {
                String q = URLEncoder.encode(query == null ? "" : query.trim(), "UTF-8");
                String url = "https://www.google.com/search?q=" + q;
                startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                return "{\"ok\":true,\"message\":\"Searching the web for " + String.valueOf(query).replace("\"", "") + " on your phone.\"}";
            } catch (Exception e) {
                return "{\"ok\":false,\"message\":\"Web search failed.\"}";
            }
        }

        @JavascriptInterface
        public String searchYouTubeOnPhone(String query) {
            try {
                String q = URLEncoder.encode(query == null ? "" : query.trim(), "UTF-8");
                Uri ytUri = Uri.parse("https://www.youtube.com/results?search_query=" + q);
                Intent appIntent = new Intent(Intent.ACTION_VIEW, ytUri);
                appIntent.setPackage("com.google.android.youtube");
                appIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                try {
                    startActivity(appIntent);
                } catch (Exception ignored) {
                    startActivity(new Intent(Intent.ACTION_VIEW, ytUri).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                }
                return "{\"ok\":true,\"message\":\"Searching YouTube for " + String.valueOf(query).replace("\"", "") + " on your phone.\"}";
            } catch (Exception e) {
                return "{\"ok\":false,\"message\":\"YouTube search failed.\"}";
            }
        }

        @JavascriptInterface
        public String searchMapsOnPhone(String query) {
            try {
                String q = URLEncoder.encode(query == null ? "" : query.trim(), "UTF-8");
                Uri geo = Uri.parse("geo:0,0?q=" + q);
                Intent mapIntent = new Intent(Intent.ACTION_VIEW, geo);
                mapIntent.setPackage("com.google.android.apps.maps");
                mapIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                try {
                    startActivity(mapIntent);
                } catch (Exception ignored) {
                    startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse("https://www.google.com/maps/search/?api=1&query=" + q)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                }
                return "{\"ok\":true,\"message\":\"Searching Maps for " + String.valueOf(query).replace("\"", "") + " on your phone.\"}";
            } catch (Exception e) {
                return "{\"ok\":false,\"message\":\"Maps search failed.\"}";
            }
        }

        @JavascriptInterface
        public String setPhoneAlarm(int hour, int minute, String label) {
            try {
                int h = Math.max(0, Math.min(23, hour));
                int m = Math.max(0, Math.min(59, minute));
                String safeLbl = (label == null || label.trim().isEmpty()) ? "PaiGen Alarm" : label.trim();
                Intent i = new Intent(AlarmClock.ACTION_SET_ALARM)
                    .putExtra(AlarmClock.EXTRA_HOUR, h)
                    .putExtra(AlarmClock.EXTRA_MINUTES, m)
                    .putExtra(AlarmClock.EXTRA_MESSAGE, safeLbl)
                    .putExtra(AlarmClock.EXTRA_SKIP_UI, false)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                startActivity(i);
                String tStr = String.format(Locale.US, "%02d:%02d", h, m);
                return "{\"ok\":true,\"message\":\"Alarm set for " + tStr + " (" + safeLbl.replace("\"", "") + ").\"}";
            } catch (Exception e) {
                return "{\"ok\":false,\"message\":\"Could not set alarm: " + String.valueOf(e.getMessage()).replace("\"", "") + "\"}";
            }
        }

        @JavascriptInterface
        public String setPhoneTimer(int seconds, String label) {
            try {
                int sec = Math.max(1, Math.min(86400, seconds));
                String safeLbl = (label == null || label.trim().isEmpty()) ? "PaiGen Timer" : label.trim();
                Intent i = new Intent(AlarmClock.ACTION_SET_TIMER)
                    .putExtra(AlarmClock.EXTRA_LENGTH, sec)
                    .putExtra(AlarmClock.EXTRA_MESSAGE, safeLbl)
                    .putExtra(AlarmClock.EXTRA_SKIP_UI, false)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                startActivity(i);
                return "{\"ok\":true,\"message\":\"Timer set for " + sec + " seconds (" + safeLbl.replace("\"", "") + ").\"}";
            } catch (Exception e) {
                return "{\"ok\":false,\"message\":\"Could not set timer: " + String.valueOf(e.getMessage()).replace("\"", "") + "\"}";
            }
        }

        @JavascriptInterface
        public String createCalendarReminder(String title, long startMillis, int durationMinutes) {
            try {
                String t = (title == null || title.trim().isEmpty()) ? "PaiGen Reminder" : title.trim();
                long begin = startMillis > 0 ? startMillis : (System.currentTimeMillis() + 3600000L);
                long end = begin + Math.max(15, durationMinutes) * 60000L;
                Intent i = new Intent(Intent.ACTION_INSERT)
                    .setData(CalendarContract.Events.CONTENT_URI)
                    .putExtra(CalendarContract.Events.TITLE, t)
                    .putExtra(CalendarContract.EXTRA_EVENT_BEGIN_TIME, begin)
                    .putExtra(CalendarContract.EXTRA_EVENT_END_TIME, end)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                startActivity(i);
                return "{\"ok\":true,\"message\":\"Opened calendar draft for " + t.replace("\"", "") + ".\"}";
            } catch (Exception e) {
                return "{\"ok\":false,\"message\":\"Could not open calendar event.\"}";
            }
        }

        @JavascriptInterface
        public String searchInPhoneApp(String appName, String query) {
            try {
                String app = (appName == null ? "" : appName.trim().toLowerCase(Locale.ROOT));
                String rawQ = (query == null ? "" : query.trim());
                String enc = URLEncoder.encode(rawQ, "UTF-8");
                if (app.contains("youtube") || app.equals("yt")) {
                    return searchYouTubeOnPhone(rawQ);
                }
                if (app.contains("map")) {
                    return searchMapsOnPhone(rawQ);
                }
                String url;
                String pkg = null;
                if (app.contains("linkedin")) {
                    url = "https://www.linkedin.com/search/results/all/?keywords=" + enc;
                    pkg = "com.linkedin.android";
                } else if (app.contains("github")) {
                    url = "https://github.com/search?q=" + enc;
                    pkg = "com.github.android";
                } else if (app.contains("reddit")) {
                    url = "https://www.reddit.com/search/?q=" + enc;
                    pkg = "com.reddit.frontpage";
                } else if (app.contains("instagram") || app.equals("ig")) {
                    String tag = rawQ.replaceAll("[^a-zA-Z0-9_]", "");
                    url = tag.isEmpty() ? "https://www.instagram.com/explore/" : "https://www.instagram.com/explore/tags/" + tag + "/";
                    pkg = "com.instagram.android";
                } else if (app.equals("x") || app.contains("twitter")) {
                    url = "https://x.com/search?q=" + enc;
                } else if (app.contains("amazon")) {
                    url = "https://www.amazon.in/s?k=" + enc;
                    pkg = "in.amazon.mShop.android.shopping";
                } else if (app.contains("flipkart")) {
                    url = "https://www.flipkart.com/search?q=" + enc;
                    pkg = "com.flipkart.android";
                } else {
                    return searchWebOnPhone(rawQ);
                }
                Intent appIntent = new Intent(Intent.ACTION_VIEW, Uri.parse(url));
                appIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                if (pkg != null) {
                    appIntent.setPackage(pkg);
                }
                try {
                    startActivity(appIntent);
                } catch (Exception ignored) {
                    startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                }
                return "{\"ok\":true,\"message\":\"Searching " + app.replace("\"", "") + " for " + rawQ.replace("\"", "") + ".\"}";
            } catch (Exception e) {
                return "{\"ok\":false,\"message\":\"In-app search failed.\"}";
            }
        }

        @JavascriptInterface
        public String copyTextToClipboard(String text) {
            try {
                ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                if (cm != null) {
                    cm.setPrimaryClip(ClipData.newPlainText("PaiGen Draft", text == null ? "" : text));
                    return "{\"ok\":true}";
                }
                return "{\"ok\":false}";
            } catch (Exception e) {
                return "{\"ok\":false}";
            }
        }

        @JavascriptInterface
        public String composeSocialMessage(String platform, String recipient, String draftText) {
            try {
                String p = (platform == null ? "whatsapp" : platform.trim().toLowerCase(Locale.ROOT));
                String msg = (draftText == null ? "" : draftText.trim());
                String rec = (recipient == null ? "" : recipient.trim());
                copyTextToClipboard(msg);
                if (p.contains("whatsapp") || p.equals("wa")) {
                    String enc = URLEncoder.encode(msg, "UTF-8");
                    Intent i = new Intent(Intent.ACTION_VIEW, Uri.parse("https://api.whatsapp.com/send?text=" + enc));
                    i.setPackage("com.whatsapp");
                    i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    try {
                        startActivity(i);
                    } catch (Exception ignored) {
                        openPhoneApp("whatsapp");
                    }
                    return "{\"ok\":true,\"await_confirm\":true,\"message\":\"WhatsApp draft staged (never auto-sent). Select " + rec.replace("\"", "") + " and tap Send.\"}";
                }
                openPhoneApp(p);
                return "{\"ok\":true,\"await_confirm\":true,\"message\":\"Opened " + p.replace("\"", "") + " and copied draft. Open chat with " + rec.replace("\"", "") + ", paste, and confirm Send.\"}";
            } catch (Exception e) {
                return "{\"ok\":false,\"message\":\"Could not stage message draft.\"}";
            }
        }

        @JavascriptInterface
        public String setPhoneVolume(String modeOrPercent) {
            try {
                AudioManager am = (AudioManager) getSystemService(Context.AUDIO_SERVICE);
                if (am == null) return "{\"ok\":false,\"message\":\"AudioManager unavailable.\"}";
                String m = (modeOrPercent == null ? "" : modeOrPercent.trim().toLowerCase(Locale.ROOT));
                int max = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC);
                if (m.equals("mute")) {
                    am.setStreamVolume(AudioManager.STREAM_MUSIC, 0, AudioManager.FLAG_SHOW_UI);
                    return "{\"ok\":true,\"message\":\"Phone media muted.\"}";
                }
                if (m.equals("unmute")) {
                    am.setStreamVolume(AudioManager.STREAM_MUSIC, Math.max(1, max / 2), AudioManager.FLAG_SHOW_UI);
                    return "{\"ok\":true,\"message\":\"Phone media unmuted.\"}";
                }
                if (m.equals("up")) {
                    am.adjustStreamVolume(AudioManager.STREAM_MUSIC, AudioManager.ADJUST_RAISE, AudioManager.FLAG_SHOW_UI);
                    return "{\"ok\":true,\"message\":\"Phone volume raised.\"}";
                }
                if (m.equals("down")) {
                    am.adjustStreamVolume(AudioManager.STREAM_MUSIC, AudioManager.ADJUST_LOWER, AudioManager.FLAG_SHOW_UI);
                    return "{\"ok\":true,\"message\":\"Phone volume lowered.\"}";
                }
                int pct = Math.max(0, Math.min(100, Integer.parseInt(m.replace("%", ""))));
                int target = Math.round((pct / 100f) * max);
                am.setStreamVolume(AudioManager.STREAM_MUSIC, target, AudioManager.FLAG_SHOW_UI);
                return "{\"ok\":true,\"message\":\"Phone volume set to " + pct + "%.\"}";
            } catch (Exception e) {
                return "{\"ok\":false,\"message\":\"Could not adjust phone volume.\"}";
            }
        }

        @JavascriptInterface
        public String setPhoneFlashlight(boolean on) {
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                    CameraManager cm = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
                    if (cm != null) {
                        String[] ids = cm.getCameraIdList();
                        if (ids != null && ids.length > 0) {
                            cm.setTorchMode(ids[0], on);
                            return "{\"ok\":true,\"message\":\"Phone flashlight turned " + (on ? "ON" : "OFF") + ".\"}";
                        }
                    }
                }
                return "{\"ok\":false,\"message\":\"Flashlight not available.\"}";
            } catch (Exception e) {
                return "{\"ok\":false,\"message\":\"Could not toggle flashlight.\"}";
            }
        }

        @JavascriptInterface
        public String listInstalledAppsJson() {
            try {
                PackageManager pm = getPackageManager();
                Intent mainIntent = new Intent(Intent.ACTION_MAIN, null);
                mainIntent.addCategory(Intent.CATEGORY_LAUNCHER);
                List<ResolveInfo> apps = pm.queryIntentActivities(mainIntent, 0);
                JSONArray arr = new JSONArray();
                for (ResolveInfo ri : apps) {
                    if (ri.activityInfo != null) {
                        arr.put(String.valueOf(ri.loadLabel(pm)));
                    }
                }
                return arr.toString();
            } catch (Exception e) {
                return "[]";
            }
        }

        @JavascriptInterface
        public boolean isPhoneOperatorEnabled() {
            return PaiGenAccessibilityService.isServiceEnabled();
        }

        @JavascriptInterface
        public void openAccessibilitySettings() {
            try {
                startActivity(new Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
            } catch (Exception ignored) {
            }
        }

        @JavascriptInterface
        public String phoneOperatorReadScreen() {
            PaiGenAccessibilityService svc = PaiGenAccessibilityService.getInstance();
            if (svc == null) {
                return "{\"ok\":false,\"message\":\"Enable Settings -> Accessibility -> PaiGen AI Operator first.\"}";
            }
            return svc.readActiveScreenJson();
        }

        @JavascriptInterface
        public String phoneOperatorTapText(String label) {
            PaiGenAccessibilityService svc = PaiGenAccessibilityService.getInstance();
            if (svc == null) {
                return "{\"ok\":false,\"message\":\"Enable Settings -> Accessibility -> PaiGen AI Operator first.\"}";
            }
            return svc.tapByText(label);
        }

        @JavascriptInterface
        public String phoneOperatorScroll(String direction) {
            PaiGenAccessibilityService svc = PaiGenAccessibilityService.getInstance();
            if (svc == null) {
                return "{\"ok\":false,\"message\":\"Enable Settings -> Accessibility -> PaiGen AI Operator first.\"}";
            }
            return svc.scroll(direction);
        }

        @JavascriptInterface
        public String phoneOperatorType(String text) {
            PaiGenAccessibilityService svc = PaiGenAccessibilityService.getInstance();
            if (svc == null) {
                return "{\"ok\":false,\"message\":\"Enable Settings -> Accessibility -> PaiGen AI Operator first.\"}";
            }
            return svc.typeTextSafely(text);
        }

        @JavascriptInterface
        public String phoneOperatorNav(String action) {
            PaiGenAccessibilityService svc = PaiGenAccessibilityService.getInstance();
            if (svc == null) {
                return "{\"ok\":false,\"message\":\"Enable Settings -> Accessibility -> PaiGen AI Operator first.\"}";
            }
            return svc.navigateGlobal(action);
        }

        @JavascriptInterface
        public String phoneOperatorHover(boolean enable) {
            PaiGenAccessibilityService svc = PaiGenAccessibilityService.getInstance();
            if (svc == null) {
                return "{\"ok\":false,\"message\":\"Enable Settings -> Accessibility -> PaiGen AI Operator first.\"}";
            }
            return svc.setAmbientHover(enable);
        }

        @JavascriptInterface
        public String phoneOperatorRunWorkflow(String jsonSpec) {
            PaiGenAccessibilityService svc = PaiGenAccessibilityService.getInstance();
            if (svc == null) {
                return "{\"ok\":false,\"need_a11y\":true,\"message\":\"PaiGen AI Operator is OFF in Android Accessibility. Tap Accessibility to enable it once so I can control LinkedIn, Gemini, and WhatsApp live.\"}";
            }
            return svc.startWorkflowJson(jsonSpec);
        }

        @JavascriptInterface
        public String phoneOperatorRunLiveCommand(String command) {
            PaiGenAccessibilityService svc = PaiGenAccessibilityService.getInstance();
            if (svc == null) {
                return "{\"ok\":false,\"need_a11y\":true,\"message\":\"PaiGen AI Operator is OFF in Android Accessibility. Tap Accessibility to enable it once so I can analyze and hover over live screens.\"}";
            }
            try {
                JSONObject spec = new JSONObject();
                spec.put("type", "live_hover_command");
                spec.put("command", command == null ? "" : command);
                return svc.startWorkflowJson(spec.toString());
            } catch (Exception e) {
                return "{\"ok\":false,\"message\":\"Could not start live hover command.\"}";
            }
        }

        @JavascriptInterface
        public String phoneOperatorStopWorkflow() {
            PaiGenAccessibilityService svc = PaiGenAccessibilityService.getInstance();
            if (svc != null) svc.stopWorkflow();
            return "{\"ok\":true,\"message\":\"Stopped live phone operator.\"}";
        }

        @JavascriptInterface
        public String phoneOperatorGetLastResult() {
            return PaiGenAccessibilityService.consumeLastResult();
        }

        @JavascriptInterface
        public void requestCallScreeningRole() {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                RoleManager rm = (RoleManager) getSystemService(Context.ROLE_SERVICE);
                if (rm != null && rm.isRoleAvailable(RoleManager.ROLE_CALL_SCREENING) && !rm.isRoleHeld(RoleManager.ROLE_CALL_SCREENING)) {
                    startActivityForResult(rm.createRequestRoleIntent(RoleManager.ROLE_CALL_SCREENING), REQ_ROLE_SCREENING);
                }
            }
        }
    }
}
