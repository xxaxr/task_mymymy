

(function () {
    var missing = [];
    if (typeof React === 'undefined') missing.push('React');
    if (typeof ReactDOM === 'undefined') missing.push('ReactDOM');
    if (typeof Babel === 'undefined') missing.push('Babel');

    function showFatalError(title, detail) {
        var root = document.getElementById('root');
        if (!root) return;
        root.style.cssText = 'display:flex;align-items:center;justify-content:center;height:100vh;background:#0f172a;font-family:sans-serif;padding:2rem;box-sizing:border-box;';
        root.innerHTML = '<div style="max-width:520px;background:#1e293b;border:1px solid #ef4444;border-radius:12px;padding:2rem;color:#f8fafc;text-align:center;">'
            + '<div style="font-size:2rem;margin-bottom:0.75rem;">&#9888;</div>'
            + '<h2 style="color:#ef4444;margin:0 0 0.75rem;font-size:1.2rem;">页面加载失败</h2>'
            + '<p style="color:#94a3b8;margin:0 0 0.75rem;font-size:0.9rem;">' + title + '</p>'
            + (detail ? '<p style="color:#64748b;font-size:0.8rem;word-break:break-word;margin:0;">' + detail + '</p>' : '')
            + '<p style="color:#64748b;font-size:0.8rem;margin-top:1rem;">请刷新页面重试。若问题持续，请检查网络连接。</p>'
            + '</div>';
    }

    if (missing.length > 0) {
        showFatalError(
            '必需依赖库加载失败：' + missing.join(', ') + '。',
            '通常由网络错误或 CDN 故障导致。'
        );
        window.__startupFailed = true;
    }

    window.addEventListener('error', function (e) {
        if (window.__startupFailed) return;
        var root = document.getElementById('root');
        if (root && root.childElementCount === 0) {
            showFatalError(
                '启动错误导致页面无法加载。',
                e.message ? e.message.slice(0, 200) : '未知错误'
            );
            window.__startupFailed = true;
        }
    });

    window.addEventListener('unhandledrejection', function (e) {
        if (window.__startupFailed) return;
        var root = document.getElementById('root');
        if (root && root.childElementCount === 0) {
            var msg = (e.reason && e.reason.message) ? e.reason.message : String(e.reason);
            showFatalError(
                '启动错误导致页面无法加载。',
                msg.slice(0, 200)
            );
            window.__startupFailed = true;
        }
    });
})();
