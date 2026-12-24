(() => {
  const root = document.documentElement;
  const preference = matchMedia('(prefers-color-scheme: dark)');
  let choice;
  try { choice = localStorage.getItem('theme'); } catch { /* Storage may be disabled. */ }
  function apply() {
    const dark = choice ? choice === 'dark' : preference.matches;
    root.dataset.theme = dark ? 'dark' : 'light';
    document.getElementById('themeToggle')?.setAttribute('aria-pressed', String(dark));
    document.querySelector('meta[name="theme-color"]').content = dark ? '#101723' : '#f5f7fb';
  }
  apply();
  preference.addEventListener('change', apply);
  document.addEventListener('DOMContentLoaded', () => {
    apply();
    document.getElementById('themeToggle').onclick = () => {
      choice = root.dataset.theme === 'dark' ? 'light' : 'dark';
      try { localStorage.setItem('theme', choice); } catch { /* Keep this page usable. */ }
      apply();
    };
  });
})();
