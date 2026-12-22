"use strict";

/**
 * VisionVerify AI — Canlı Supabase Kimlik Doğrulama (Giriş ve Kayıt) Denetleyicisi (login.html)
 */

(function initLoginPage(VV) {
  let mode = "login";
  const dom = {};

  function cacheDom() {
    const ids = {
      heading: "login-heading",
      subtitle: "login-subtitle",
      form: "auth-form",
      nameField: "register-name-field",
      fullname: "auth-fullname",
      email: "auth-email",
      password: "auth-password",
      togglePwd: "btn-toggle-password",
      extraRow: "auth-extra-row",
      forgotBtn: "btn-forgot-password",
      submitBtn: "btn-auth-submit",
      switchText: "auth-switch-text",
      switchBtn: "btn-auth-switch",
      topRegisterBtn: "btn-top-register",
    };
    Object.entries(ids).forEach(([k, id]) => {
      dom[k] = document.getElementById(id);
    });
  }

  function updateModeUi() {
    const isRegister = mode === "register";
    dom.heading.textContent = isRegister ? "Kayıt Ol" : "Giriş Yap";
    dom.subtitle.textContent = isRegister
      ? "Yeni Kullanıcı Hesabı Oluşturun"
      : "Adli Bilişim ve Görsel Doğrulama Platformu";
    dom.nameField.classList.toggle("hidden", !isRegister);
    dom.extraRow.classList.toggle("hidden", isRegister);
    dom.submitBtn.textContent = isRegister ? "Hesap Oluştur" : "Giriş Yap";
    dom.switchText.textContent = isRegister ? "Zaten hesabınız var mı?" : "Hesabınız yok mu?";
    dom.switchBtn.textContent = isRegister ? "Giriş Yapın" : "Kayıt Olun";
    dom.topRegisterBtn.textContent = isRegister ? "Giriş Yap" : "Kayıt Ol";
  }

  async function handleSubmit(event) {
    event.preventDefault();
    const email = dom.email.value.trim();
    const password = dom.password.value;
    const fullName = dom.fullname.value.trim();

    if (!email || !email.includes("@")) {
      VV.showToast("Lütfen geçerli bir e-posta adresi girin.", "error");
      return;
    }
    if (password.length < 6) {
      VV.showToast("Şifre en az 6 karakter olmalıdır.", "error");
      return;
    }
    if (mode === "register" && fullName.length < 2) {
      VV.showToast("Lütfen ad soyad bilginizi girin.", "error");
      return;
    }

    dom.submitBtn.disabled = true;
    dom.submitBtn.textContent = mode === "register" ? "Hesap Oluşturuluyor..." : "Giriş Yapılıyor...";

    try {
      if (mode === "register") {
        const result = await VV.auth.signUp(fullName, email, password);
        if (result?.session) {
          VV.showToast("Hesabınız oluşturuldu, yönlendiriliyorsunuz...", "success");
          window.location.replace("index.html");
          return;
        }
        VV.showToast(
          "Kayıt başarılı! E-posta adresinize gönderilen doğrulama bağlantısına tıkladıktan sonra giriş yapabilirsiniz.",
          "success"
        );
        mode = "login";
        updateModeUi();
      } else {
        await VV.auth.signIn(email, password);
        window.location.replace("index.html");
      }
    } catch (err) {
      VV.showToast(VV.translateAuthError(err, "İşlem tamamlanamadı."), "error");
    } finally {
      dom.submitBtn.disabled = false;
      updateModeUi();
    }
  }

  async function handleForgotPassword() {
    const email = dom.email.value.trim();
    if (!email || !email.includes("@")) {
      VV.showToast("Şifre sıfırlamak için önce e-posta adresinizi girin.", "info");
      dom.email.focus();
      return;
    }
    try {
      await VV.auth.resetPassword(email);
      VV.showToast("Şifre sıfırlama bağlantısı e-posta adresinize gönderildi.", "success");
    } catch (err) {
      VV.showToast(VV.translateAuthError(err, "Şifre sıfırlama e-postası gönderilemedi."), "error");
    }
  }

  document.addEventListener("DOMContentLoaded", async () => {
    const alreadySignedIn = await VV.auth.redirectIfAuthenticated();
    if (alreadySignedIn) {
      return;
    }

    cacheDom();
    dom.form.addEventListener("submit", handleSubmit);
    dom.switchBtn.addEventListener("click", () => {
      mode = mode === "login" ? "register" : "login";
      updateModeUi();
    });
    dom.topRegisterBtn.addEventListener("click", () => {
      mode = mode === "login" ? "register" : "login";
      updateModeUi();
    });
    dom.forgotBtn.addEventListener("click", handleForgotPassword);
    dom.togglePwd.addEventListener("click", () => {
      const hidden = dom.password.type === "password";
      dom.password.type = hidden ? "text" : "password";
      dom.togglePwd.querySelector("span").textContent = hidden ? "visibility_off" : "visibility";
    });

    document.querySelectorAll("[data-info-action]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const text = btn.dataset.infoAction === "about"
          ? "VisionVerify AI — Manisa Celal Bayar Üniversitesi Görüntü İşleme ve Görsel Doğrulama Projesi."
          : "Destek için sistem yöneticisi ile iletişime geçebilirsiniz.";
        VV.showToast(text, "info");
      });
    });
  });
})(window.VV);
