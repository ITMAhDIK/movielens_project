/* MovieLens 100K — navigation helpers + image lightbox (shared, offline-safe)
   گروه: فاطمه افشار و مهدی کریمی */
(function () {
  'use strict';
  var overlay, imgEl, capEl, closeBtn, lastFocus = null;

  function build() {
    overlay = document.createElement('div');
    overlay.className = 'lightbox';
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-modal', 'true');
    overlay.setAttribute('aria-label', 'نمایش بزرگ تصویر');
    overlay.hidden = true;
    overlay.innerHTML =
      '<button type="button" class="lightbox-close" aria-label="بستن">✕</button>' +
      '<figure class="lightbox-fig"><img alt=""><figcaption></figcaption></figure>';
    document.body.appendChild(overlay);
    imgEl = overlay.querySelector('img');
    capEl = overlay.querySelector('figcaption');
    closeBtn = overlay.querySelector('.lightbox-close');
    closeBtn.addEventListener('click', close);
    overlay.addEventListener('click', function (e) {
      if (e.target === overlay || e.target.classList.contains('lightbox-fig')) close();
    });
    document.addEventListener('keydown', function (e) {
      if (overlay.hidden) return;
      if (e.key === 'Escape') { e.stopPropagation(); e.preventDefault(); close(); }
      if (e.key === 'Tab') { e.preventDefault(); closeBtn.focus(); }
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight' ||
          e.key === 'ArrowUp' || e.key === 'ArrowDown' || e.key === ' ') {
        e.stopPropagation(); /* arrows/space must not navigate slides while open */
      }
    }, true);
  }

  function open(src, alt, caption, trigger) {
    if (!overlay) build();
    lastFocus = trigger || document.activeElement;
    imgEl.src = src;
    imgEl.alt = alt || '';
    capEl.textContent = caption || alt || '';
    capEl.style.display = capEl.textContent ? '' : 'none';
    overlay.hidden = false;
    document.body.classList.add('lightbox-open');
    requestAnimationFrame(function () { overlay.classList.add('show'); });
    closeBtn.focus();
  }

  function close() {
    if (!overlay || overlay.hidden) return;
    overlay.classList.remove('show');
    overlay.hidden = true;
    imgEl.removeAttribute('src');
    document.body.classList.remove('lightbox-open');
    if (lastFocus && lastFocus.focus) lastFocus.focus();
  }

  function captionFor(image) {
    var fig = image.closest('figure');
    var cap = fig ? fig.querySelector('figcaption') : null;
    return cap ? cap.textContent.trim() : (image.getAttribute('alt') || '');
  }


  /* ---- navigation: back button (history, fallback home) + back-to-top ---- */
  function initNav() {
    document.querySelectorAll('[data-back]').forEach(function (el) {
      el.addEventListener('click', function () {
        var home = el.getAttribute('data-home') || '../index.html';
        if (window.history.length > 1 && document.referrer &&
            new URL(document.referrer).origin === window.location.origin) {
          window.history.back();
        } else if (window.history.length > 1 && window.location.protocol === 'file:') {
          window.history.back();
        } else {
          window.location.href = home;
        }
      });
    });
    if (document.body.hasAttribute('data-backtotop')) {
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'backtop';
      btn.setAttribute('aria-label', 'بازگشت به بالای صفحه');
      btn.textContent = '↑';
      document.body.appendChild(btn);
      var onScroll = function () {
        btn.classList.toggle('show', window.scrollY > 600);
      };
      window.addEventListener('scroll', onScroll, { passive: true });
      onScroll();
      btn.addEventListener('click', function () {
        window.scrollTo({ top: 0, behavior: 'smooth' });
      });
    }
  }

  function init() {
    initNav();
    document.querySelectorAll('figure img, .figs img, .slide img').forEach(function (image) {
      image.classList.add('zoomable');
      image.setAttribute('tabindex', '0');
      image.setAttribute('role', 'button');
      image.setAttribute('aria-label', 'بزرگ‌نمایی تصویر: ' + (image.getAttribute('alt') || ''));
      image.addEventListener('click', function (e) {
        e.stopPropagation();
        open(image.currentSrc || image.src, image.getAttribute('alt'), captionFor(image), image);
      });
      image.addEventListener('keydown', function (e) {
        if (e.key === 'Enter') {
          e.stopPropagation();
          open(image.currentSrc || image.src, image.getAttribute('alt'), captionFor(image), image);
        }
      });
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
