/**
 * live_charts.js
 * Polls /api/live/prices every 60 seconds and updates KPI cards if present.
 */

const POLL_INTERVAL_MS = 60000;  // 60 seconds

function updateLiveKpi(data) {
  const map = {
    'live-gold': data.gold  ? '$' + data.gold.toLocaleString('en-US', {minimumFractionDigits:2}) : null,
    'live-oil':  data.oil   ? '$' + data.oil.toFixed(2)  : null,
    'live-dxy':  data.dxy   ? data.dxy.toFixed(2)        : null,
  };
  for (const [id, val] of Object.entries(map)) {
    const el = document.getElementById(id);
    if (el && val) {
      el.textContent = val;
      el.classList.add('flash');
      setTimeout(() => el.classList.remove('flash'), 600);
    }
  }
}

async function pollLivePrices() {
  try {
    const res  = await fetch('/api/live/prices');
    const data = await res.json();
    if (!data.error) updateLiveKpi(data);
  } catch (e) {
    // Silent fail — live prices are optional
  }
}

// Start polling if live KPI elements exist on the page
if (document.getElementById('live-gold') ||
    document.getElementById('live-oil')  ||
    document.getElementById('live-dxy')) {
  pollLivePrices();
  setInterval(pollLivePrices, POLL_INTERVAL_MS);
}
