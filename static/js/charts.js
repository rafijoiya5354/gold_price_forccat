/**
 * charts.js
 * Shared Plotly chart utility functions used across multiple pages.
 */

/**
 * Safely parse and render a Plotly JSON string into a container div.
 * @param {string} divId   - Target element ID
 * @param {string} jsonStr - Plotly JSON string from server
 */
function renderPlotly(divId, jsonStr) {
  try {
    const parsed = JSON.parse(jsonStr);
    Plotly.newPlot(divId, parsed.data, parsed.layout, window.PLOTLY_CONFIG || { responsive: true });
  } catch (e) {
    console.error('Chart render failed for #' + divId, e);
    const el = document.getElementById(divId);
    if (el) el.innerHTML = '<p style="color:#888;padding:20px;">Chart unavailable</p>';
  }
}

/**
 * Build an Actual vs Predicted time-series overlay chart.
 */
function buildAvpChart(divId, dates, actuals, preds) {
  Plotly.newPlot(divId, [
    {
      x: dates, y: actuals,
      mode: 'lines', name: 'Actual',
      line: { color: '#FFD700', width: 1.5 },
    },
    {
      x: dates, y: preds,
      mode: 'lines', name: 'Predicted',
      line: { color: '#2196F3', width: 1.5, dash: 'dash' },
    },
  ], {
    template: 'plotly_dark',
    xaxis: { title: 'Date' },
    yaxis: { title: 'Gold Price (USD)' },
    height: 380,
    margin: { l: 50, r: 20, t: 20, b: 40 },
    legend: { orientation: 'h', y: 1.1 },
  }, window.PLOTLY_CONFIG || { responsive: true });
}

/**
 * Build a simple line chart.
 */
function buildLineChart(divId, dates, values, name, color, title) {
  Plotly.newPlot(divId, [{
    x: dates, y: values,
    mode: 'lines', name: name,
    line: { color: color, width: 1.8 },
    fill: 'tozeroy',
    fillcolor: color.replace(')', ', 0.08)').replace('rgb', 'rgba'),
  }], {
    template: 'plotly_dark',
    title: title,
    xaxis: { title: 'Date' },
    yaxis: { title: name },
    height: 360,
    margin: { l: 50, r: 20, t: 40, b: 40 },
  }, window.PLOTLY_CONFIG || { responsive: true });
}
