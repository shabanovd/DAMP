/* Двуязычная страница демо: язык из ?lang=, иначе из localStorage, иначе английский.
 *
 * Тексты страницы лежат в атрибутах data-en (русский — в разметке), тексты дашборда — в двух сборках:
 * dashboard.js (русская) и dashboard.en.js (английская, собирается export.py по engine/i18n.json).
 * Переключатель — ссылка ?lang=ru / ?lang=en; скрипт запоминает выбор и перезагружает страницу.
 */
(() => {
  const lang = window.DAMP_LANG === "ru" ? "ru" : "en";  // язык выбран в <head> страницы

  addEventListener("DOMContentLoaded", () => {
    if (lang === "en") {
      for (const element of document.querySelectorAll("[data-en]")) {
        element.textContent = element.dataset.en;
      }
      for (const element of document.querySelectorAll("[data-en-title]")) {
        element.title = element.dataset.enTitle;
      }
    }
    const toggle = document.getElementById("lang");
    if (toggle) {
      toggle.textContent = lang === "ru" ? "EN" : "RU";
      toggle.href = lang === "ru" ? "?lang=en" : "?lang=ru";
      toggle.title = lang === "ru" ? "Switch to English" : "Переключить на русский";
    }
  });

  const script = document.createElement("script");
  const build = window.DAMP_BUILD ? `?v=${window.DAMP_BUILD}` : "";  // новая сборка — новый адрес, без старого кеша
  script.src = `${lang === "en" ? "dashboard.en.js" : "dashboard.js"}${build}`;
  script.async = false;
  document.body.appendChild(script);
})();
