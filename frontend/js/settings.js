"use strict";

/**
 * VisionVerify AI — Live Supabase Account & Settings Controller (settings.html)
 */

(function initSettingsPage(VV) {
  let authCtx = null;
  const dom = {};

  function cacheDom() {
    const ids = {
      avatarImg: "settings-avatar-img",
      profileName: "settings-profile-name",
      profileRole: "settings-profile-role",
      profileEmail: "settings-profile-email",
      navName: "nav-user-name",
      accountForm: "settings-account-form",
      fullname: "set-fullname",
      email: "set-email",
      autoPdf: "pref-auto-pdf",
      saveHistory: "pref-save-history",
      emailAlerts: "pref-email-alerts",
      defaultMode: "pref-default-mode",
      passwordForm: "settings-password-form",
      pwdCurrent: "pwd-current",
      pwdNew: "pwd-new",
      pwdConfirm: "pwd-confirm",
      engineForm: "settings-engine-form",
      hardware: "pref-hardware",
      confidence: "pref-confidence",
      confidenceVal: "pref-confidence-val",
    };
    Object.entries(ids).forEach(([k, id]) => {
      dom[k] = document.getElementById(id);
    });
  }

  function hydrateForm(profile, prefs) {
    dom.profileName.textContent = profile.full_name;
    if (dom.profileRole) {
      const isAdmin = profile.role === "admin";
      dom.profileRole.textContent = VV.formatRoleLabel(profile.role);
      dom.profileRole.className = `profile-role-badge${isAdmin ? " profile-role-badge--admin" : ""}`;
    }
    dom.profileEmail.textContent = profile.email;
    if (dom.navName) {
      dom.navName.textContent = profile.full_name;
    }

    dom.fullname.value = profile.full_name;
    dom.email.value = profile.email;
    dom.autoPdf.checked = Boolean(prefs.auto_pdf_report);
    dom.saveHistory.checked = Boolean(prefs.save_history);
    dom.emailAlerts.checked = Boolean(prefs.email_notifications);
    dom.defaultMode.value = prefs.default_analysis_mode || "standard";
    dom.hardware.value = prefs.hardware_policy || "auto";
    dom.confidence.value = String(prefs.min_person_confidence ?? 35);
    dom.confidenceVal.textContent = `%${prefs.min_person_confidence ?? 35}`;
  }

  function switchTab(tabName) {
    document.querySelectorAll("[data-settings-tab]").forEach((btn) => {
      const active = btn.dataset.settingsTab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll("[data-settings-pane]").forEach((pane) => {
      pane.classList.toggle("hidden", pane.dataset.settingsPane !== tabName);
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    authCtx = await VV.auth.requireAuth();
    if (!authCtx) {
      return;
    }

    cacheDom();
    dom.avatarImg.src = authCtx.profile.avatar_url || authCtx.avatarUrl;
    hydrateForm(authCtx.profile, authCtx.preferences);

    document.querySelectorAll("[data-settings-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.settingsTab));
    });

    dom.accountForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const res = await VV.auth.updateProfileAndPrefs(
          authCtx.user.id,
          {
            full_name: dom.fullname.value.trim() || authCtx.profile.full_name,
            email: dom.email.value.trim() || authCtx.profile.email,
          },
          {
            auto_pdf_report: dom.autoPdf.checked,
            save_history: dom.saveHistory.checked,
            email_notifications: dom.emailAlerts.checked,
            default_analysis_mode: dom.defaultMode.value,
          }
        );
        authCtx.profile = res.profile;
        authCtx.preferences = res.preferences;
        hydrateForm(res.profile, res.preferences);
        VV.showToast("Hesap bilgileri ve tercihler Supabase veritabanına kaydedildi.", "success");
      } catch (err) {
        VV.showToast(err.message || "Bilgiler kaydedilemedi.", "error");
      }
    });

    dom.passwordForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const submitBtn = dom.passwordForm.querySelector('button[type="submit"]');
      if (!dom.pwdCurrent.value) {
        VV.showToast("Lütfen mevcut şifrenizi girin.", "error");
        return;
      }
      if (dom.pwdNew.value.length < 8) {
        VV.showToast("Yeni şifre en az 8 karakter olmalıdır.", "error");
        return;
      }
      if (dom.pwdNew.value !== dom.pwdConfirm.value) {
        VV.showToast("Yeni şifreler birbiriyle eşleşmiyor.", "error");
        return;
      }
      if (submitBtn) {
        submitBtn.disabled = true;
      }
      try {
        await VV.auth.verifyAndChangePassword(
          dom.pwdCurrent.value,
          dom.pwdNew.value
        );
        dom.passwordForm.reset();
        VV.showToast("Mevcut şifre doğrulandı ve yeni şifreniz güncellendi.", "success");
      } catch (err) {
        VV.showToast(err.message || "Şifre güncellenemedi.", "error");
      } finally {
        if (submitBtn) {
          submitBtn.disabled = false;
        }
      }
    });

    dom.confidence.addEventListener("input", () => {
      dom.confidenceVal.textContent = `%${dom.confidence.value}`;
    });

    dom.engineForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const updatedPrefs = await VV.auth.updateEnginePrefs(
          authCtx.user.id,
          dom.hardware.value,
          Number(dom.confidence.value)
        );
        authCtx.preferences = updatedPrefs;
        hydrateForm(authCtx.profile, updatedPrefs);
        VV.showToast("Model ve donanım tercihleri Supabase veritabanına kaydedildi.", "success");
      } catch (err) {
        VV.showToast(err.message || "Tercihler kaydedilemedi.", "error");
      }
    });
  });
})(window.VV);
