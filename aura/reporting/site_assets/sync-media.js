(() => {
  // Buffer only a pair the user starts. Full blobs avoid repeated range requests
  // during native scrubbing; the production media themselves remain unchanged.
  const loads = new WeakMap(), controllers = new Set();
  const visible = new IntersectionObserver(entries => entries.forEach(entry => {
    if (!entry.isIntersecting) return;
    entry.target.querySelectorAll('video').forEach(v => { v.preload = 'metadata'; });
    visible.unobserve(entry.target);
  }), {rootMargin: '200px'});
  const load = video => {
    if (!loads.has(video)) loads.set(video, (async () => {
      const source = video.getAttribute('src');
      if (!source) throw Error('Awaiting video');
      video.dataset.originalSrc = source;
      const response = await fetch(source);
      if (!response.ok) throw Error('Could not load video. Try again.');
      video.src = URL.createObjectURL(await response.blob());
      video.preload = 'auto'; video.load();
    })().catch(error => { loads.delete(video); throw error; }));
    return loads.get(video);
  };
  const ready = video => new Promise((resolve, reject) => {
    const check = () => {
      if (video.error) finish(Error('Could not decode video'));
      else if (video.readyState >= 3 && !video.seeking) finish();
    };
    const finish = error => {
      clearTimeout(timeout); clearInterval(poll);
      error ? reject(error) : resolve();
    };
    const timeout = setTimeout(() => finish(Error('Video request timed out. Try again.')), 30000);
    const poll = setInterval(check, 40); check();
  });
  const initialize = () => document.querySelectorAll('.c3-case').forEach(card => {
    const proxy = card.querySelector('[data-proxy-video]');
    const model = card.querySelector('[data-model-video]');
    const columns = card.querySelector('.c3-columns');
    if (!proxy || !model || !columns || card.querySelector('[data-pair-controls]')) return;
    visible.observe(card);
    const videos = [proxy, model], ignoredPause = new WeakSet(), seeks = new WeakMap();
    videos.forEach(v => { v.muted = v.defaultMuted = true; v.loop = false; });
    let intent = false, generation = 0, starting = false, baseRate = 1, clock = 0;
    const rates = new WeakMap();
    const tools = document.createElement('div'); tools.dataset.pairControls = '';
    const status = document.createElement('span'); status.setAttribute('role', 'status');
    const pauseMedia = () => videos.forEach(v => {
      if (!v.paused) { ignoredPause.add(v); v.pause(); }
    });
    const rate = (v, value) => { rates.set(v, value); if (v.playbackRate !== value) v.playbackRate = value; };
    const stop = () => {
      intent = false; generation++; starting = false; pauseMedia();
      videos.forEach(v => rate(v, baseRate)); status.textContent = 'Paused';
    };
    controllers.add(stop);
    const seek = (v, time) => {
      time = Math.max(0, Math.min(time, Number.isFinite(v.duration) ? v.duration : time));
      if (Math.abs(v.currentTime - time) > .015) { seeks.set(v, time); v.currentTime = time; }
    };
    const play = async (source = proxy, restart = false) => {
      controllers.forEach(other => { if (other !== stop) other(); });
      const token = ++generation, time = restart || source.ended ? 0 : source.currentTime;
      intent = true; starting = true; pauseMedia(); status.textContent = 'Buffering both videos…';
      try {
        await Promise.all(videos.map(load));
        if (token !== generation) return;
        await Promise.all(videos.map(ready));
        if (token !== generation) return;
        videos.forEach(v => { seek(v, time); rate(v, baseRate); });
        await Promise.all(videos.map(ready));
        if (token !== generation) return;
        await Promise.all(videos.map(v => v.play()));
        if (token !== generation) { if (!intent) pauseMedia(); return; }
        starting = false; status.textContent = 'Playing together';
      } catch (error) {
        if (token === generation) { stop(); status.textContent = error.message; }
      }
    };
    const buttons = [];
    [['Play together', () => play()], ['Pause both', stop], ['Restart together', () => play(proxy, true)]].forEach(([label, action]) => {
      const b = document.createElement('button'); b.type = 'button'; b.textContent = label;
      b.addEventListener('click', action); tools.append(b); buttons.push(b);
    });
    tools.append(status); columns.before(tools);
    const connected = () => videos.every(v => Boolean(v.getAttribute('src')));
    const refresh = () => {
      buttons.forEach(b => b.disabled = !connected());
      if (!intent) status.textContent = connected() ? 'Ready to play together' : 'Awaiting video';
    };
    refresh();
    new MutationObserver(refresh).observe(model, {attributes: true, attributeFilter: ['src']});
    videos.forEach(video => {
      video.addEventListener('play', () => { if (!intent && connected()) play(video); });
      video.addEventListener('pause', () => {
        if (ignoredPause.has(video)) { ignoredPause.delete(video); return; }
        if (intent && !video.seeking && !video.ended) stop();
      });
      video.addEventListener('ended', stop);
      video.addEventListener('seeking', () => {
        if (seeks.has(video) || starting) return;
        pauseMedia();
      });
      video.addEventListener('seeked', () => {
        if (seeks.has(video)) { seeks.delete(video); return; }
        if (starting) return;
        const other = video === proxy ? model : proxy;
        if (intent) play(video); else if (other.readyState) seek(other, video.currentTime);
      });
      video.addEventListener('ratechange', () => {
        if (Math.abs(video.playbackRate - (rates.get(video) || 1)) < .001) return;
        baseRate = video.playbackRate; videos.forEach(v => rate(v, baseRate));
      });
      video.addEventListener('waiting', () => {
        if (intent && !starting && !video.seeking) play(video);
      });
      video.addEventListener('error', () => { if (!starting) { stop(); status.textContent = 'Could not load video'; } });
    });
    // Natural playback never writes currentTime. Small rate adjustments close
    // clock drift without repeatedly flushing the decoder with hard seeks.
    const tick = time => {
      if (intent && !starting && time - clock > 200 && videos.every(v => !v.paused && !v.seeking)) {
        clock = time;
        const drift = proxy.currentTime - model.currentTime;
        rate(model, baseRate * (Math.abs(drift) > .06 ? (drift > 0 ? 1.04 : .96) : 1));
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
  initialize(); document.addEventListener('report-media-updated', initialize);
})();
