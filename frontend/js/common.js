"use strict";

/**
 * VisionVerify AI — Shared Core Module
 * Live Supabase Auth + RLS Profile/Settings + Strict Route Guards + Forensic Canvas Engine.
 */

(function initVisionVerifyCore(globalScope) {
  const SUPABASE_URL = "https://tepfxzqxaeaqvcutxaga.supabase.co";
  const SUPABASE_PUBLISHABLE_KEY = "sb_publishable_ZrwibjDifqoSXdyjQkLLZg_3GoMOCs3";

  function resolveApiBaseUrl() {
    try {
      const override = localStorage.getItem("vv_api_base_url");
      if (override && override.trim()) {
        return override.trim().replace(/\/+$/, "");
      }
    } catch {
      // Ignore storage access errors
    }
    if (globalScope.VISIONVERIFY_API_URL) {
      return String(globalScope.VISIONVERIFY_API_URL).replace(/\/+$/, "");
    }
    const host = window.location.hostname;
    if (host === "emirthtl.me" || host === "www.emirthtl.me" || host === "emirthtl.github.io") {
      return "https://api.emirthtl.me";
    }
    if (window.location.protocol === "file:") {
      return "https://api.emirthtl.me";
    }
    return "";
  }

  const API_CONFIG = Object.freeze({
    get apiBaseUrl() {
      return resolveApiBaseUrl();
    },
    maxUploadBytes: 15 * 1024 * 1024,
    allowedExtensions: Object.freeze(["jpg", "jpeg", "png", "gif", "webp"]),
    allowedMimeTypes: Object.freeze(["image/jpeg", "image/png", "image/gif", "image/webp"]),
    pageSize: 5,
  });

  const FACE_PALETTE = Object.freeze(["#38BDF8", "#A855F7", "#10B981", "#F59E0B"]);
  const imageCache = new Map();
  let toastTimer = null;
  let supabaseClient = null;

  function getSupabase() {
    if (supabaseClient) {
      return supabaseClient;
    }
    if (!globalScope.supabase || typeof globalScope.supabase.createClient !== "function") {
      throw new Error("Supabase SDK yüklenemedi. İnternet bağlantınızı kontrol edin.");
    }
    supabaseClient = globalScope.supabase.createClient(SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, {
      auth: {
        persistSession: true,
        autoRefreshToken: true,
        detectSessionInUrl: true,
      },
    });
    return supabaseClient;
  }

  /* ------------------------------------------------------------------------
     Pure Helpers & Toast Notifications
     ------------------------------------------------------------------------ */

  function createEl(tag, className, text) {
    const el = document.createElement(tag);
    if (className) {
      el.className = className;
    }
    if (text !== undefined) {
      el.textContent = String(text);
    }
    return el;
  }

  function getExtension(filename) {
    const parts = String(filename || "").toLowerCase().split(".");
    return parts.length > 1 ? parts.pop() : "";
  }

  function formatBytes(bytes) {
    if (bytes < 1024) {
      return `${bytes} B`;
    }
    if (bytes < 1024 * 1024) {
      return `${Math.round(bytes / 1024)} KB`;
    }
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function formatDateStamp(dateObj) {
    const pad = (n) => String(n).padStart(2, "0");
    return `${pad(dateObj.getDate())}.${pad(dateObj.getMonth() + 1)}.${dateObj.getFullYear()} - ${pad(dateObj.getHours())}:${pad(dateObj.getMinutes())}`;
  }

  function makeShortHash(seedText) {
    let h1 = 0x811c9dc5;
    let h2 = 0x1000193;
    for (let i = 0; i < seedText.length; i += 1) {
      const code = seedText.charCodeAt(i);
      h1 = Math.imul(h1 ^ code, 0x01000193) >>> 0;
      h2 = Math.imul(h2 ^ (code + i), 0x27d4eb2d) >>> 0;
    }
    return `${h1.toString(16).padStart(8, "0")}...${h2.toString(16).padStart(8, "0")}`;
  }

  function delay(ms) {
    return new Promise((resolve) => window.setTimeout(resolve, ms));
  }

  function showToast(message, variant) {
    const banner = document.getElementById("toast-banner");
    const icon = document.getElementById("toast-icon");
    const msg = document.getElementById("toast-message");
    if (!banner || !icon || !msg) {
      return;
    }

    const iconMap = { error: "error", success: "check_circle", info: "info" };
    const tone = variant || "info";
    icon.textContent = iconMap[tone] || "info";
    msg.textContent = message;
    banner.className = `toast-banner toast-banner--${tone}`;

    if (toastTimer) {
      window.clearTimeout(toastTimer);
    }
    toastTimer = window.setTimeout(() => {
      banner.classList.add("hidden");
    }, 4500);
  }

  function translateAuthError(rawMessage) {
    const msg = String(rawMessage || "").toLowerCase();
    if (msg.includes("invalid login credentials")) {
      return "E-posta adresi veya şifre hatalı.";
    }
    if (msg.includes("email not confirmed")) {
      return "E-posta adresiniz henüz doğrulanmamış. Lütfen gelen kutunuzdaki onay bağlantısına tıklayın.";
    }
    if (msg.includes("user already registered") || msg.includes("already been registered")) {
      return "Bu e-posta adresi ile zaten kayıtlı bir hesap var.";
    }
    if (msg.includes("password should be at least")) {
      return "Şifre en az 6 karakter olmalıdır.";
    }
    if (msg.includes("rate limit") || msg.includes("too many requests")) {
      return "Çok fazla deneme yapıldı. Lütfen kısa bir süre bekleyip tekrar deneyin.";
    }
    if (msg.includes("invalid email")) {
      return "Lütfen geçerli bir e-posta adresi girin.";
    }
    return rawMessage || "Kimlik doğrulama sırasında bir hata oluştu.";
  }

  /* ------------------------------------------------------------------------
     Live Supabase Authentication, Profile & Route Guard
     ------------------------------------------------------------------------ */

  const DEFAULT_PREFS = Object.freeze({
    auto_pdf_report: true,
    save_history: true,
    email_notifications: true,
    default_analysis_mode: "standard",
    hardware_policy: "auto",
    min_person_confidence: 35,
  });

  async function ensureAndLoadProfile(authUser) {
    const sb = getSupabase();
    const fallbackName =
      authUser.user_metadata?.full_name ||
      String(authUser.email || "Kullanıcı").split("@")[0];

    let { data: profile } = await sb
      .from("users")
      .select("id, full_name, email, role, avatar_url")
      .eq("id", authUser.id)
      .maybeSingle();

    if (!profile) {
      const insertRes = await sb
        .from("users")
        .upsert(
          {
            id: authUser.id,
            full_name: fallbackName,
            email: String(authUser.email || "").toLowerCase(),
          },
          { onConflict: "id" }
        )
        .select("id, full_name, email, role, avatar_url")
        .single();
      profile = insertRes.data || {
        id: authUser.id,
        full_name: fallbackName,
        email: authUser.email,
        role: "user",
        avatar_url: null,
      };
    }

    let { data: prefs } = await sb
      .from("user_preferences")
      .select("auto_pdf_report, save_history, email_notifications, default_analysis_mode, hardware_policy, min_person_confidence")
      .eq("user_id", authUser.id)
      .maybeSingle();

    if (!prefs) {
      const prefRes = await sb
        .from("user_preferences")
        .upsert({ user_id: authUser.id, ...DEFAULT_PREFS }, { onConflict: "user_id" })
        .select("auto_pdf_report, save_history, email_notifications, default_analysis_mode, hardware_policy, min_person_confidence")
        .single();
      prefs = prefRes.data || { ...DEFAULT_PREFS };
    }

    return { profile, preferences: prefs };
  }

  function wireToastClose() {
    const closeBtn = document.getElementById("btn-close-toast");
    const banner = document.getElementById("toast-banner");
    if (closeBtn && banner) {
      closeBtn.addEventListener("click", () => banner.classList.add("hidden"));
    }
  }

  function formatRoleLabel(role) {
    return role === "admin" ? "Admin" : "Kullanıcı";
  }

  function formatAgeRange(person, compact) {
    if (!person || person.faceDetected === false || person.age === null || person.age === undefined) {
      return compact ? "?" : "Yüz Yok";
    }
    let minAge = person.ageMin;
    let maxAge = person.ageMax;
    if (minAge === null || minAge === undefined || maxAge === null || maxAge === undefined) {
      const rounded = Math.max(1, Math.round(Number(person.age)));
      const margin = rounded <= 12 ? 2 : rounded <= 45 ? 3 : 5;
      minAge = Math.max(1, rounded - margin);
      maxAge = Math.min(100, rounded + margin);
    }
    if (compact) {
      return `${minAge}-${maxAge}`;
    }
    return person.ageRange || `${minAge} - ${maxAge} Yaş`;
  }

  function hydrateNavbar(profile, avatarUrl) {
    const navName = document.getElementById("nav-user-name");
    const navRole = document.getElementById("nav-user-role");
    const navAvatar = document.getElementById("nav-user-avatar");
    if (navName) {
      navName.textContent = profile.full_name;
    }
    if (navRole) {
      const isAdmin = profile.role === "admin";
      navRole.textContent = `Oturum Açık • ${formatRoleLabel(profile.role)}`;
      navRole.className = `user-role-pill${isAdmin ? " user-role-pill--admin" : ""}`;
    }
    if (navAvatar) {
      navAvatar.src = profile.avatar_url || avatarUrl;
    }

    const logoutBtn = document.getElementById("btn-logout");
    if (logoutBtn) {
      logoutBtn.addEventListener("click", async () => {
        logoutBtn.disabled = true;
        await auth.signOut();
        window.location.replace("login.html");
      });
    }
  }

  const auth = {
    async requireAuth() {
      wireToastClose();
      try {
        const sb = getSupabase();
        const { data, error } = await sb.auth.getSession();
        if (error || !data?.session?.user) {
          window.location.replace("login.html");
          return null;
        }

        const { profile, preferences } = await ensureAndLoadProfile(data.session.user);
        const avatarUrl = generateStudentAvatar();
        hydrateNavbar(profile, avatarUrl);

        sb.auth.onAuthStateChange((eventName, nextSession) => {
          if (eventName === "SIGNED_OUT" || !nextSession) {
            window.location.replace("login.html");
          }
        });

        document.body.classList.remove("auth-pending");
        return { session: data.session, user: data.session.user, profile, preferences, avatarUrl };
      } catch {
        window.location.replace("login.html");
        return null;
      }
    },

    async redirectIfAuthenticated() {
      wireToastClose();
      try {
        const sb = getSupabase();
        const { data } = await sb.auth.getSession();
        if (data?.session?.user) {
          window.location.replace("index.html");
          return true;
        }
      } catch {
        // Stay on login page
      }
      return false;
    },

    async signIn(email, password) {
      const sb = getSupabase();
      const { data, error } = await sb.auth.signInWithPassword({ email, password });
      if (error) {
        throw new Error(translateAuthError(error.message));
      }
      return data;
    },

    async signUp(fullName, email, password) {
      const sb = getSupabase();
      const { data, error } = await sb.auth.signUp({
        email,
        password,
        options: {
          data: { full_name: fullName },
          emailRedirectTo: `${window.location.origin}/index.html`,
        },
      });
      if (error) {
        throw new Error(translateAuthError(error.message));
      }
      return data;
    },

    async signOut() {
      const sb = getSupabase();
      imageCache.clear();
      await sb.auth.signOut();
    },

    async resetPassword(email) {
      const sb = getSupabase();
      const { error } = await sb.auth.resetPasswordForEmail(email, {
        redirectTo: `${window.location.origin}/settings.html`,
      });
      if (error) {
        throw new Error(translateAuthError(error.message));
      }
    },

    async verifyAndChangePassword(currentPassword, newPassword) {
      const sb = getSupabase();
      if (!currentPassword) {
        throw new Error("Lütfen mevcut şifrenizi girin.");
      }
      if (newPassword.length < 8) {
        throw new Error("Yeni şifre en az 8 karakter olmalıdır.");
      }
      if (currentPassword === newPassword) {
        throw new Error("Yeni şifre mevcut şifrenizle aynı olamaz.");
      }

      const { data: userData, error: userErr } = await sb.auth.getUser();
      const authEmail = userData?.user?.email;
      if (userErr || !authEmail) {
        throw new Error("Aktif oturum doğrulanamadı. Lütfen yeniden giriş yapın.");
      }

      const verifier = globalScope.supabase.createClient(SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, {
        auth: {
          persistSession: false,
          autoRefreshToken: false,
          detectSessionInUrl: false,
        },
      });
      const { data: verifyData, error: verifyErr } = await verifier.auth.signInWithPassword({
        email: authEmail,
        password: currentPassword,
      });

      if (verifyErr || !verifyData?.session || !verifyData?.user) {
        throw new Error("Mevcut şifreniz yanlış. Şifre güncellenmedi.");
      }

      const { error: updateErr } = await sb.auth.updateUser({ password: newPassword });
      if (updateErr) {
        throw new Error(translateAuthError(updateErr.message));
      }
    },

    async updateProfileAndPrefs(userId, profileUpdates, prefUpdates) {
      const sb = getSupabase();

      const { data: updatedProfile, error: profErr } = await sb
        .from("users")
        .update({
          full_name: profileUpdates.full_name,
          email: profileUpdates.email.toLowerCase(),
        })
        .eq("id", userId)
        .select("id, full_name, email, role, avatar_url")
        .single();

      if (profErr) {
        throw new Error(profErr.message || "Profil bilgileri güncellenemedi.");
      }

      const { data: updatedPrefs, error: prefErr } = await sb
        .from("user_preferences")
        .upsert({ user_id: userId, ...prefUpdates }, { onConflict: "user_id" })
        .select("auto_pdf_report, save_history, email_notifications, default_analysis_mode, hardware_policy, min_person_confidence")
        .single();

      if (prefErr) {
        throw new Error(prefErr.message || "Uygulama tercihleri kaydedilemedi.");
      }

      return { profile: updatedProfile, preferences: updatedPrefs };
    },

    async updateEnginePrefs(userId, hardwarePolicy, minConfidence) {
      const sb = getSupabase();
      const { data, error } = await sb
        .from("user_preferences")
        .upsert(
          {
            user_id: userId,
            hardware_policy: hardwarePolicy,
            min_person_confidence: minConfidence,
          },
          { onConflict: "user_id" }
        )
        .select("auto_pdf_report, save_history, email_notifications, default_analysis_mode, hardware_policy, min_person_confidence")
        .single();

      if (error) {
        throw new Error(error.message || "Donanım tercihleri kaydedilemedi.");
      }
      return data;
    },
  };

  /* ------------------------------------------------------------------------
     Procedural Offline Avatar & Temporary Preview Analysis Store
     (Replaced by Python FastAPI + Supabase analyses in next phase)
     ------------------------------------------------------------------------ */

  function generateStudentAvatar() {
    const canvas = document.createElement("canvas");
    canvas.width = 160;
    canvas.height = 160;
    const ctx = canvas.getContext("2d");

    const bg = ctx.createLinearGradient(0, 0, 160, 160);
    bg.addColorStop(0, "#E2E8F0");
    bg.addColorStop(1, "#CBD5E1");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, 160, 160);

    ctx.fillStyle = "#3B5B82";
    ctx.beginPath();
    ctx.ellipse(80, 155, 58, 44, 0, Math.PI, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#E2E8F0";
    ctx.beginPath();
    ctx.moveTo(64, 122);
    ctx.lineTo(96, 122);
    ctx.lineTo(80, 152);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#EAC09F";
    ctx.fillRect(70, 96, 20, 26);
    ctx.beginPath();
    ctx.ellipse(80, 72, 28, 34, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#1E293B";
    ctx.beginPath();
    ctx.arc(80, 58, 30, Math.PI * 0.92, Math.PI * 2.08);
    ctx.fill();

    ctx.strokeStyle = "#1E293B";
    ctx.lineWidth = 2.6;
    ctx.strokeRect(58, 64, 18, 12);
    ctx.strokeRect(84, 64, 18, 12);
    ctx.beginPath();
    ctx.moveTo(76, 70);
    ctx.lineTo(84, 70);
    ctx.stroke();

    ctx.strokeStyle = "#7C4A32";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(80, 82, 8, 0.15 * Math.PI, 0.85 * Math.PI);
    ctx.stroke();

    return canvas.toDataURL("image/png");
  }

  function drawSilhouette(ctx, cx, cy, scale, jacket, skin, hair) {
    ctx.save();
    ctx.fillStyle = jacket;
    ctx.beginPath();
    ctx.ellipse(cx, cy + 135 * scale, 82 * scale, 96 * scale, 0, Math.PI, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = skin;
    ctx.fillRect(cx - 16 * scale, cy + 36 * scale, 32 * scale, 34 * scale);
    ctx.fillStyle = hair;
    ctx.beginPath();
    ctx.ellipse(cx, cy - 2 * scale, 54 * scale, 64 * scale, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = skin;
    ctx.beginPath();
    ctx.ellipse(cx, cy + 4 * scale, 44 * scale, 54 * scale, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = hair;
    ctx.beginPath();
    ctx.arc(cx, cy - 16 * scale, 47 * scale, Math.PI * 0.95, Math.PI * 2.05);
    ctx.fill();
    ctx.fillStyle = "#1E293B";
    ctx.beginPath();
    ctx.arc(cx - 15 * scale, cy - 4 * scale, 4 * scale, 0, Math.PI * 2);
    ctx.arc(cx + 15 * scale, cy - 4 * scale, 4 * scale, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#7A4835";
    ctx.lineWidth = 2.8 * scale;
    ctx.beginPath();
    ctx.arc(cx, cy + 16 * scale, 14 * scale, 0.12 * Math.PI, 0.88 * Math.PI);
    ctx.stroke();
    ctx.restore();
  }

  function generateSampleScene(theme, people) {
    const canvas = document.createElement("canvas");
    canvas.width = 720;
    canvas.height = 450;
    const ctx = canvas.getContext("2d");
    const bg = ctx.createLinearGradient(0, 0, 720, 450);
    bg.addColorStop(0, theme.top);
    bg.addColorStop(1, theme.bottom);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, 720, 450);
    ctx.fillStyle = theme.glow;
    ctx.beginPath();
    ctx.arc(360, 90, 195, 0, Math.PI * 2);
    ctx.fill();
    people.forEach((p) => {
      drawSilhouette(ctx, p.cx * 0.75, p.cy * 0.75, p.scale * 0.75, p.jacket, p.skin, p.hair);
    });
    return canvas.toDataURL("image/jpeg", 0.82);
  }

  function buildSeedRecords() {
    const campusImg = generateSampleScene(
      { top: "#273B2C", bottom: "#3D4652", glow: "rgba(251, 191, 36, 0.09)" },
      [
        { cx: 345, cy: 255, scale: 1.25, jacket: "#2E5A88", skin: "#E8BC9E", hair: "#3B261C" },
        { cx: 585, cy: 300, scale: 1.12, jacket: "#4B647E", skin: "#E3B295", hair: "#4A2E20" },
      ]
    );
    const suspiciousImg = generateSampleScene(
      { top: "#2A1F2D", bottom: "#1C1F2A", glow: "rgba(245, 158, 11, 0.12)" },
      [{ cx: 480, cy: 265, scale: 1.32, jacket: "#4C1D95", skin: "#E3B59B", hair: "#2D1E18" }]
    );

    return [
      {
        id: "VV-2026-0042",
        imageUrl: campusImg,
        filename: "kampus_fotograf.jpg",
        format: "JPEG",
        sizeBytes: 2516582,
        width: 1920,
        height: 1280,
        dateLabel: "14.12.2026 - 17:32",
        daysAgo: 0,
        sha256: "4a8b9c2d...3f1e9a0d",
        verified: true,
        trustScore: 93.6,
        classic: { isForged: false, copyMovePct: 1.9, thresholdPct: 15.0, matches: 54, riskLabel: "Çok Düşük Risk" },
        ai: { isAi: false, xceptionFakePct: 2.4, cnnFakePct: 3.1, verdict: "Doğal / AI Üretimi Değil" },
        metadata: {
          hasExif: true,
          hasAiTag: false,
          shortStatus: "EXIF Var • AI İzi Yok",
          camera: "Apple iPhone 15 Pro (24mm, f/1.78, ISO 50)",
          software: "Bulunmadı (Düzenleme yazılımı müdahalesi yok)",
          aiTagDetail: "Tarandı, AI üretici imzası bulunmadı (Doğal)",
          captureDate: "14.12.2026 14:15:22",
        },
        persons: [
          { index: 1, label: "Kişi #01", group: "Genç Yetişkin", age: 24, confidence: 95.2, bboxNorm: { x1: 0.27, y1: 0.27, x2: 0.45, y2: 0.59 } },
          { index: 2, label: "Kişi #02", group: "Genç Yetişkin", age: 28, confidence: 91.4, bboxNorm: { x1: 0.52, y1: 0.36, x2: 0.69, y2: 0.66 } },
        ],
        demographics: "Genç Yetişkin Grubu (18-30 Yaş)",
        forensicSummary: "Görsel klasik görüntü işleme, metadata ve derin öğrenme modelleri ile taranmıştır. Yapay zeka izi, copy-move sahteciliği veya meta manipülasyonu bulunmamıştır.",
      },
      {
        id: "VV-2026-0039",
        imageUrl: suspiciousImg,
        filename: "supheli_ornek_04.jpg",
        format: "JPEG",
        sizeBytes: 1782579,
        width: 1024,
        height: 1024,
        dateLabel: "08.12.2026 - 16:45",
        daysAgo: 6,
        sha256: "f3c2d8a1...5e9b4410",
        verified: false,
        trustScore: 44.8,
        classic: { isForged: true, copyMovePct: 24.6, thresholdPct: 15.0, matches: 142, riskLabel: "Yüksek Copy-Move Şüphesi" },
        ai: { isAi: true, xceptionFakePct: 78.4, cnnFakePct: 71.2, verdict: "AI Üretimi / Manipülasyon Şüphesi Yüksek" },
        metadata: {
          hasExif: false,
          hasAiTag: true,
          shortStatus: "EXIF Yok • AI Manipülasyon İzi",
          camera: "Bulunmadı (EXIF bloğu temizlenmiş)",
          software: "XMP: Stable Diffusion / ComfyUI İzleri",
          aiTagDetail: "Tespit Edildi: iptc:DigitalSourceType = trainedAlgorithmicMedia",
          captureDate: "Mevcut Değil",
        },
        persons: [
          { index: 1, label: "Kişi #01", group: "Yetişkin", age: 32, confidence: 88.6, bboxNorm: { x1: 0.41, y1: 0.27, x2: 0.59, y2: 0.61 } },
        ],
        demographics: "Yetişkin (30-40 Yaş)",
        forensicSummary: "DİKKAT: Xception ve Özel CNN modelleri yüksek yapay zeka olasılığı raporladı. XMP bloğunda algoritmik üretim etiketi bulundu.",
      },
    ];
  }

  function recordsKeyForUser(userId) {
    return `vv_preview_records_${userId || "anon"}`;
  }

  const demoStore = {
    getRecords(userId) {
      const key = recordsKeyForUser(userId);
      try {
        const raw = localStorage.getItem(key);
        if (raw) {
          const parsed = JSON.parse(raw);
          if (Array.isArray(parsed) && parsed.length > 0) {
            return parsed;
          }
        }
      } catch {
        // Fallback to seed records
      }
      const seeded = buildSeedRecords();
      demoStore.saveRecords(userId, seeded);
      return seeded;
    },
    saveRecords(userId, records) {
      try {
        localStorage.setItem(recordsKeyForUser(userId), JSON.stringify(records.slice(0, 20)));
      } catch {
        // Ignore storage quota overflow
      }
    },
    addRecord(userId, record) {
      const items = demoStore.getRecords(userId);
      items.unshift(record);
      demoStore.saveRecords(userId, items);
      return items;
    },
    getRecordById(userId, id) {
      const items = demoStore.getRecords(userId);
      return items.find((r) => r.id === id) || items[0] || null;
    },
  };

  /* ------------------------------------------------------------------------
     Shared Forensic Canvas Renderer & Export
     ------------------------------------------------------------------------ */

  function loadImage(url) {
    if (imageCache.has(url)) {
      return Promise.resolve(imageCache.get(url));
    }
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        imageCache.set(url, img);
        resolve(img);
      };
      img.onerror = () => reject(new Error("Görsel yüklenemedi."));
      img.src = url;
    });
  }

  function boxesOverlap(a, b, gap) {
    const pad = gap ?? 3;
    return a.x < b.x + b.w + pad && a.x + a.w + pad > b.x && a.y < b.y + b.h + pad && a.y + a.h + pad > b.y;
  }

  function drawPillTag(ctx, text, anchorBox, accentHex, fontSize, placedRects, faceObstacles) {
    ctx.save();
    ctx.font = `600 ${fontSize}px Inter, -apple-system, sans-serif`;
    const padX = Math.round(fontSize * 0.50);
    const padY = Math.round(fontSize * 0.30);
    const w = Math.ceil(ctx.measureText(text).width) + padX * 2;
    const h = fontSize + padY * 2;
    const centerX = Math.round((anchorBox.x1 + anchorBox.x2) / 2 - w / 2);
    const safeX = Math.max(6, Math.min(centerX, ctx.canvas.width - w - 6));

    // Candidate Y positions ordered by closeness to the person's own face (above, below, slight nudges)
    const step = h + 3;
    const candidatesY = [
      anchorBox.y1 - h - 4,
      anchorBox.y2 + 4,
      anchorBox.y1 - h - 4 - step,
      anchorBox.y2 + 4 + step,
      anchorBox.y1 - h - 4 - step * 2,
      anchorBox.y2 + 4 + step * 2,
    ].filter((cy) => cy >= 6 && cy + h <= ctx.canvas.height - 6);

    const others = (faceObstacles || []).filter((f) => f !== anchorBox);
    let safeY = candidatesY[0] ?? Math.max(6, Math.min(anchorBox.y1 - h - 4, ctx.canvas.height - h - 6));

    if (Array.isArray(placedRects)) {
      const clearOfAll = candidatesY.find((cy) => {
        const rect = { x: safeX, y: cy, w, h };
        return (
          !placedRects.some((r) => boxesOverlap(rect, r, 3)) &&
          !others.some((f) => boxesOverlap(rect, { x: f.x1, y: f.y1, w: f.x2 - f.x1, h: f.y2 - f.y1 }, 2))
        );
      });
      const clearOfPills = clearOfAll ?? candidatesY.find(
        (cy) => !placedRects.some((r) => boxesOverlap({ x: safeX, y: cy, w, h }, r, 3))
      );
      if (clearOfPills !== undefined) {
        safeY = clearOfPills;
      }
      placedRects.push({ x: safeX, y: safeY, w, h });
    }

    ctx.fillStyle = "rgba(11, 15, 23, 0.86)";
    ctx.strokeStyle = accentHex;
    ctx.lineWidth = Math.max(1.5, fontSize * 0.11);
    ctx.beginPath();
    ctx.roundRect(safeX, safeY, w, h, 5);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#F8FAFC";
    ctx.textBaseline = "middle";
    ctx.fillText(text, safeX + padX, safeY + h / 2 + 0.5);
    ctx.restore();
  }

  function drawFaceLandmarks(ctx, box, color, compact) {
    const bw = box.x2 - box.x1;
    const bh = box.y2 - box.y1;
    const points = [
      [0.32, 0.38], [0.68, 0.38], [0.50, 0.53], [0.43, 0.57], [0.57, 0.57],
      [0.36, 0.72], [0.50, 0.76], [0.64, 0.72], [0.18, 0.58], [0.82, 0.58], [0.50, 0.90],
    ];
    ctx.save();
    ctx.fillStyle = color;
    ctx.globalAlpha = compact ? 0.65 : 0.9;
    const r = Math.max(1.5, Math.round(Math.min(bw, bh) * (compact ? 0.016 : 0.022)));
    points.forEach(([rx, ry]) => {
      ctx.beginPath();
      ctx.arc(box.x1 + bw * rx, box.y1 + bh * ry, r, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.restore();
  }

  function drawFacesLayer(ctx, record) {
    const w = ctx.canvas.width;
    const h = ctx.canvas.height;
    const persons = record.persons || [];
    const isCrowd = persons.length >= 6;
    const fontScale = isCrowd ? 0.0135 : 0.021;
    const fontSize = Math.max(10, Math.round(Math.min(w, h) * fontScale));
    const lineWidth = Math.max(1.8, Math.round(Math.min(w, h) * (isCrowd ? 0.0024 : 0.0036)));
    const placedPills = [];

    const boxes = persons.map((person) => {
      const b = person.bboxNorm;
      return {
        x1: Math.round(b.x1 * w),
        y1: Math.round(b.y1 * h),
        x2: Math.round(b.x2 * w),
        y2: Math.round(b.y2 * h),
      };
    });

    // Pass 1: draw all clean face frames and subtle landmarks first
    persons.forEach((person, idx) => {
      const color = FACE_PALETTE[idx % FACE_PALETTE.length];
      const box = boxes[idx];

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.fillStyle = `${color}14`;
      ctx.beginPath();
      ctx.roundRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1, 7);
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      if (person.faceDetected !== false) {
        drawFaceLandmarks(ctx, box, color, isCrowd);
      }
    });

    // Pass 2: draw compact Person + Age labels on top (no ID or confidence clutter)
    persons.forEach((person, idx) => {
      const color = FACE_PALETTE[idx % FACE_PALETTE.length];
      const box = boxes[idx];
      const label = isCrowd
        ? `#${person.index} • ${formatAgeRange(person, true)}`
        : `Kişi ${person.index} • ${formatAgeRange(person, false)}`;
      drawPillTag(ctx, label, box, color, fontSize, placedPills, boxes);
    });
  }

  function drawHeatmapLayer(ctx, record) {
    const w = ctx.canvas.width;
    const h = ctx.canvas.height;
    ctx.save();
    (record.persons || []).forEach((person) => {
      const b = person.bboxNorm;
      const cx = ((b.x1 + b.x2) / 2) * w;
      const cy = ((b.y1 + b.y2) / 2) * h;
      const radius = Math.max((b.x2 - b.x1) * w, (b.y2 - b.y1) * h) * 0.85;
      const grad = ctx.createRadialGradient(cx, cy, radius * 0.1, cx, cy, radius);
      if (record.verified) {
        grad.addColorStop(0, "rgba(56, 189, 248, 0.55)");
        grad.addColorStop(0.55, "rgba(16, 185, 129, 0.28)");
        grad.addColorStop(1, "rgba(16, 185, 129, 0)");
      } else {
        grad.addColorStop(0, "rgba(239, 68, 68, 0.65)");
        grad.addColorStop(0.5, "rgba(245, 158, 11, 0.35)");
        grad.addColorStop(1, "rgba(245, 158, 11, 0)");
      }
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
    });
    ctx.restore();
  }

  function drawKeypointsLayer(ctx, record, drawMatches) {
    const w = ctx.canvas.width;
    const h = ctx.canvas.height;
    const count = Math.min(48, Math.max(18, Math.round((record.classic?.matches || 36) * 0.6)));
    const pts = [];
    for (let i = 0; i < count; i += 1) {
      pts.push({
        x: (((i * 197 + 83) % 860) + 50) / 960 * w,
        y: (((i * 131 + 61) % 480) + 60) / 600 * h,
      });
    }

    ctx.save();
    if (drawMatches) {
      ctx.strokeStyle = record.classic?.isForged ? "rgba(239, 68, 68, 0.82)" : "rgba(56, 189, 248, 0.55)";
      ctx.lineWidth = Math.max(1.5, Math.min(w, h) * 0.0025);
      const pairs = record.classic?.isForged ? Math.floor(pts.length / 2) : 6;
      for (let i = 0; i < pairs; i += 1) {
        ctx.beginPath();
        ctx.moveTo(pts[i].x, pts[i].y);
        ctx.lineTo(pts[pts.length - 1 - i].x, pts[pts.length - 1 - i].y);
        ctx.stroke();
      }
    }
    pts.forEach((pt, idx) => {
      ctx.strokeStyle = idx % 2 === 0 ? "#38BDF8" : "#A855F7";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 4.5, 0, Math.PI * 2);
      ctx.stroke();
    });
    ctx.restore();
  }

  async function renderForensicCanvas(canvas, record, layer, includeId) {
    if (!canvas || !record || !record.imageUrl) {
      return;
    }
    try {
      const img = await loadImage(record.imageUrl);
      canvas.width = img.naturalWidth || 720;
      canvas.height = img.naturalHeight || 450;
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      if (layer === "faces") {
        drawFacesLayer(ctx, record, includeId);
      } else if (layer === "heatmap") {
        drawHeatmapLayer(ctx, record);
      } else if (layer === "keypoints") {
        drawKeypointsLayer(ctx, record, false);
      } else if (layer === "copymove") {
        drawKeypointsLayer(ctx, record, true);
      }
    } catch (err) {
      showToast(err.message || "Görsel önizlemesi çizilemedi.", "error");
    }
  }

  function exportJson(record) {
    if (!record) {
      return;
    }
    const clean = { ...record, imageUrl: "[embedded_image_omitted]" };
    const blob = new Blob([JSON.stringify(clean, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${record.id}_${record.filename}.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(`${record.id} JSON raporu indirildi.`, "success");
  }

  function exportPdf(record) {
    if (!record) {
      return;
    }
    showToast(`${record.id} PDF yazdırma penceresi açılıyor...`, "info");
    window.print();
  }

  async function resolveFreshAccessToken(forceRefresh) {
    try {
      const sb = getSupabase();
      if (forceRefresh) {
        const { data } = await sb.auth.refreshSession();
        return data?.session?.access_token || null;
      }
      const { data } = await sb.auth.getSession();
      const session = data?.session;
      if (!session) {
        return null;
      }
      const expiresAtSec = Number(session.expires_at || 0);
      const nowSec = Math.floor(Date.now() / 1000);
      if (expiresAtSec > 0 && expiresAtSec - nowSec < 60) {
        const refreshed = await sb.auth.refreshSession();
        if (refreshed.data?.session?.access_token) {
          return refreshed.data.session.access_token;
        }
      }
      return session.access_token || null;
    } catch {
      return null;
    }
  }

  async function backendRequest(path, options) {
    const opts = options || {};
    const sendWithToken = async (token) => {
      const headers = new Headers(opts.headers || {});
      if (token) {
        headers.set("Authorization", `Bearer ${token}`);
      }
      return fetch(`${API_CONFIG.apiBaseUrl}${path}`, {
        method: opts.method || "GET",
        headers,
        body: opts.body,
        cache: "no-store",
      });
    };

    const token = await resolveFreshAccessToken(false);
    let response = await sendWithToken(token);

    // If token just expired or was rotated, refresh Supabase session once and retry
    if (response.status === 401) {
      const freshToken = await resolveFreshAccessToken(true);
      if (freshToken && freshToken !== token) {
        response = await sendWithToken(freshToken);
      }
    }

    if (response.status === 204) {
      return null;
    }
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      const err = new Error(payload.detail || `API hatası (HTTP ${response.status}).`);
      err.status = response.status;
      throw err;
    }
    return payload;
  }

  const api = {
    getHealth() {
      return backendRequest("/api/health");
    },
    analyzeImage(file, mode, saveHistory) {
      const formData = new FormData();
      formData.append("file", file);
      const query = new URLSearchParams({
        mode: mode || "standard",
        save_history: String(saveHistory !== false),
      });
      return backendRequest(`/api/analyze?${query.toString()}`, {
        method: "POST",
        body: formData,
      });
    },
    listAnalyses(params) {
      const query = new URLSearchParams();
      if (params?.q) query.set("q", params.q);
      if (params?.date) query.set("date", params.date);
      if (params?.status) query.set("status", params.status);
      if (params?.people) query.set("people", params.people);
      query.set("page", String(params?.page || 1));
      query.set("page_size", String(params?.pageSize || API_CONFIG.pageSize));
      return backendRequest(`/api/analyses?${query.toString()}`);
    },
    getAnalysisDetail(reportCode) {
      return backendRequest(`/api/analyses/${encodeURIComponent(reportCode)}`);
    },
  };

  function drawEmptyCanvas(canvas, text) {
    if (!canvas) {
      return;
    }
    canvas.width = 720;
    canvas.height = 420;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#0A0E15";
    ctx.fillRect(0, 0, 720, 420);
    ctx.fillStyle = "#64748B";
    ctx.font = "500 16px Inter, -apple-system, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(text || "Sol panelden görsel yükleyin ve Analizi Başlat'a tıklayın", 360, 210);
  }

  globalScope.VV = Object.freeze({
    config: API_CONFIG,
    auth,
    api,
    demoStore,
    createEl,
    getExtension,
    formatBytes,
    formatDateStamp,
    formatRoleLabel,
    formatAgeRange,
    makeShortHash,
    delay,
    showToast,
    renderForensicCanvas,
    drawEmptyCanvas,
    exportJson,
    exportPdf,
  });
})(window);
