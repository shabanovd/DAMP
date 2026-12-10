/* Демо-оформление: убрать панель «Level 3», перенумеровать оставшиеся 1…4 и собрать их в сетку 2×2.
 *
 * Панели уровней строит dashboard.js из модели (уровень 0 и уровни 1–4). Здесь после сборки скрывается панель с
 * бейджем 3, остальные получают номера 1…4 по порядку, сетка — две колонки. Данные не меняются: карты и кусочки
 * остальных уровней считаются и показываются как раньше.
 */
(() => {
  const EN = window.DAMP_LANG !== "ru";

  function arrange() {
    const levels = document.getElementById("levels");
    if (!levels) return false;
    const cards = [...levels.children];
    if (cards.length < 5) return false;  // ещё не собраны (уровень 0 + четыре уровня)
    for (const card of cards) {
      const badge = card.querySelector(".badge");
      if (badge && badge.textContent.trim() === "3") card.style.display = "none";  // панель уровня 3
    }
    let number = 0;
    for (const card of cards) {
      if (card.style.display === "none") continue;
      number += 1;
      const badge = card.querySelector(".badge");
      const title = card.querySelector(".head b");
      if (badge) badge.textContent = String(number);
      if (title) title.textContent = EN ? `Level ${number}` : `Уровень ${number}`;
    }
    levels.style.gridTemplateColumns = "repeat(2, minmax(0, 1fr))";
    window.dispatchEvent(new Event("resize"));  // холсты пересчитывают размеры под новые панели
    return true;
  }

  addEventListener("DOMContentLoaded", () => {
    const levels = document.getElementById("levels");
    if (!levels) return;
    const observer = new MutationObserver(() => { if (arrange()) observer.disconnect(); });
    observer.observe(levels, {childList: true});
    arrange();
  });
})();
