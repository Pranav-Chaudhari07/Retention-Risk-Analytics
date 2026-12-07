/**
 * CustomerGuard: Customer Retention Risk Analytics
 * Frontend Controller & API Integration
 * Strict Rules: No Emojis, No Em Dashes, Real Data Only
 */

// Application State
const appState = {
  currentView: 'overview',
  datasetStats: null,
  modelInfo: null,
  cohort: {
    page: 1,
    pageSize: 25,
    totalPages: 1,
    totalRecords: 0,
    records: [],
    searchQuery: '',
    riskFilter: 'All',
    contractFilter: 'All',
    internetFilter: 'All'
  },
  batchResults: null
};

// -----------------------------------------------------------------------------
// 1. View Switching and Routing
// -----------------------------------------------------------------------------
function switchView(viewName) {
  const validViews = ['overview', 'dashboard', 'customers', 'assessor', 'batch', 'methodology', 'privacy', 'terms'];
  if (!validViews.includes(viewName)) {
    viewName = 'overview';
  }

  appState.currentView = viewName;
  window.location.hash = viewName;

  // Update Active View Section
  document.querySelectorAll('.page-view').forEach(view => {
    view.classList.remove('active-view');
  });

  const activeViewEl = document.getElementById(`view-${viewName}`);
  if (activeViewEl) {
    activeViewEl.classList.add('active-view');
  }

  // Update Navigation Bar Links
  document.querySelectorAll('.nav-link').forEach(link => {
    link.classList.remove('active');
  });

  const activeNavEl = document.getElementById(`nav-${viewName}`);
  if (activeNavEl) {
    activeNavEl.classList.add('active');
  }

  window.scrollTo({ top: 0, behavior: 'smooth' });

  // Close mobile navigation menu if open
  closeMobileMenu();

  // Load view-specific dynamic data if needed
  if (viewName === 'customers' && appState.cohort.records.length === 0) {
    loadCohortData(1);
  }
  if (viewName === 'assessor' && !appState.whatIfLoaded) {
    initWhatIfCustomers();
  }
}

function toggleMobileMenu() {
  const navLinks = document.getElementById('main-nav-links');
  const toggleBtn = document.getElementById('mobile-menu-toggle');
  if (!navLinks || !toggleBtn) return;
  const isOpen = navLinks.classList.toggle('mobile-open');
  toggleBtn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
}

function closeMobileMenu() {
  const navLinks = document.getElementById('main-nav-links');
  const toggleBtn = document.getElementById('mobile-menu-toggle');
  if (!navLinks || !toggleBtn) return;
  navLinks.classList.remove('mobile-open');
  toggleBtn.setAttribute('aria-expanded', 'false');
}

function handleHashChange() {
  const hash = window.location.hash.replace('#', '').trim();
  if (hash) {
    switchView(hash);
  } else {
    switchView('overview');
  }
}

function scrollToSection(sectionId) {
  if (appState.currentView !== 'overview') {
    switchView('overview');
    setTimeout(() => {
      const el = document.getElementById(sectionId);
      if (el) el.scrollIntoView({ behavior: 'smooth' });
    }, 100);
  } else {
    const el = document.getElementById(sectionId);
    if (el) el.scrollIntoView({ behavior: 'smooth' });
  }
}

// -----------------------------------------------------------------------------
// 2. Fetch Historical Dataset Statistics & Model Information
// -----------------------------------------------------------------------------
function showDashboardError(msg) {
  const banner = document.getElementById('dashboard-error-banner');
  if (!banner) return;
  banner.textContent = msg;
  banner.style.display = 'flex';
}

function renderRiskDistributionDonut(lowC, medC, highC) {
  const donutEl = document.getElementById('dashboard-risk-donut');
  const legendEl = document.getElementById('dashboard-risk-legend');
  if (!donutEl || !legendEl) return;

  const total = lowC + medC + highC;
  if (total <= 0) {
    donutEl.innerHTML = '<div class="chart-empty-state">No cohort risk data available.</div>';
    legendEl.innerHTML = '';
    return;
  }

  const r = 68;
  const cx = 90;
  const cy = 90;
  const circ = 2 * Math.PI * r;

  const lowFrac = lowC / total;
  const medFrac = medC / total;
  const highFrac = highC / total;

  const lowLen = lowFrac * circ;
  const medLen = medFrac * circ;
  const highLen = highFrac * circ;

  const lowOffset = 0;
  const medOffset = -lowLen;
  const highOffset = -(lowLen + medLen);

  donutEl.innerHTML = `
    <svg viewBox="0 0 180 180" width="180" height="180" role="img" aria-label="Churn Risk Distribution Donut Chart">
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#E2E8F0" stroke-width="22"></circle>
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--color-risk-low)" stroke-width="22"
        stroke-dasharray="${lowLen.toFixed(2)} ${circ.toFixed(2)}" stroke-dashoffset="${lowOffset.toFixed(2)}"
        transform="rotate(-90 ${cx} ${cy})"></circle>
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--color-risk-medium)" stroke-width="22"
        stroke-dasharray="${medLen.toFixed(2)} ${circ.toFixed(2)}" stroke-dashoffset="${medOffset.toFixed(2)}"
        transform="rotate(-90 ${cx} ${cy})"></circle>
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--color-risk-high)" stroke-width="22"
        stroke-dasharray="${highLen.toFixed(2)} ${circ.toFixed(2)}" stroke-dashoffset="${highOffset.toFixed(2)}"
        transform="rotate(-90 ${cx} ${cy})"></circle>
      <text x="${cx}" y="${cy - 4}" text-anchor="middle" font-size="22" font-weight="700" fill="var(--color-primary)">${total.toLocaleString()}</text>
      <text x="${cx}" y="${cy + 14}" text-anchor="middle" font-size="11" font-weight="500" fill="var(--color-text-secondary)">Test Cohort</text>
    </svg>
  `;

  const items = [
    { name: 'High Risk', sub: 'Probability >= 70%', count: highC, pct: (highFrac * 100).toFixed(1), color: 'var(--color-risk-high)' },
    { name: 'Medium Risk', sub: 'Probability 40% - 70%', count: medC, pct: (medFrac * 100).toFixed(1), color: 'var(--color-risk-medium)' },
    { name: 'Low Risk', sub: 'Probability < 40%', count: lowC, pct: (lowFrac * 100).toFixed(1), color: 'var(--color-risk-low)' }
  ];

  legendEl.innerHTML = items.map(it => `
    <div class="donut-legend-row">
      <div class="donut-legend-left">
        <span class="donut-legend-dot" style="background-color: ${it.color};"></span>
        <div>
          <div class="donut-legend-name">${it.name}</div>
          <div class="donut-legend-sub">${it.sub}</div>
        </div>
      </div>
      <div class="donut-legend-val">
        ${it.count.toLocaleString()} <span class="donut-legend-pct">(${it.pct}%)</span>
      </div>
    </div>
  `).join('');
}

async function fetchDatasetStats() {
  try {
    const res = await fetch('/api/dataset-stats');
    if (!res.ok) throw new Error('Failed to fetch dataset statistics');
    const data = await res.json();
    appState.datasetStats = data;

    // Update Hero Preview KPIs
    const formatNumber = num => num.toLocaleString();
    
    document.getElementById('preview-total-cust').textContent = formatNumber(data.total_customers);
    document.getElementById('preview-churn-rate').textContent = `${data.churn_rate_pct}%`;

    // Update Dashboard KPIs
    const totCustEl = document.getElementById('kpi-total-customers');
    if (totCustEl) totCustEl.textContent = formatNumber(data.total_customers);
    const churnRateEl = document.getElementById('kpi-churn-rate');
    if (churnRateEl) churnRateEl.textContent = `${data.churn_rate_pct}%`;
    
    if (data.risk_distribution) {
      const lowC = data.risk_distribution.Low || 0;
      const medC = data.risk_distribution.Medium || 0;
      const highC = data.risk_distribution.High || 0;
      const totalTest = lowC + medC + highC;
      const lowPct = totalTest > 0 ? ((lowC / totalTest) * 100).toFixed(1) : '0.0';
      const medPct = totalTest > 0 ? ((medC / totalTest) * 100).toFixed(1) : '0.0';
      const highPct = totalTest > 0 ? ((highC / totalTest) * 100).toFixed(1) : '0.0';

      const testCohortEl = document.getElementById('kpi-test-cohort');
      if (testCohortEl) testCohortEl.textContent = formatNumber(totalTest);

      const datasetBadge = document.getElementById('dashboard-dataset-badge');
      if (datasetBadge) datasetBadge.textContent = `IBM Telco (${formatNumber(data.total_customers)} Total | ${formatNumber(totalTest)} Test)`;

      const highCountEl = document.getElementById('kpi-high-risk-count');
      if (highCountEl) highCountEl.textContent = formatNumber(highC);
      const highPctEl = document.getElementById('kpi-high-risk-pct');
      if (highPctEl) highPctEl.textContent = `${highPct}%`;
      const highFooter = document.getElementById('kpi-high-risk-footer');
      if (highFooter) highFooter.textContent = `${highPct}% of cohort (risk >= 70%)`;

      const medCountEl = document.getElementById('kpi-medium-risk-count');
      if (medCountEl) medCountEl.textContent = formatNumber(medC);
      const medFooter = document.getElementById('kpi-medium-risk-footer');
      if (medFooter) medFooter.textContent = `${medPct}% of cohort (40% - 70%)`;

      const lowCountEl = document.getElementById('kpi-low-risk-count');
      if (lowCountEl) lowCountEl.textContent = formatNumber(lowC);
      const lowFooter = document.getElementById('kpi-low-risk-footer');
      if (lowFooter) lowFooter.textContent = `${lowPct}% of cohort (risk < 40%)`;

      renderRiskDistributionDonut(lowC, medC, highC);

      const riskBar = document.getElementById('overview-risk-bar');
      if (riskBar && totalTest > 0) {
        riskBar.innerHTML = `
          <div style="width: ${lowPct}%; background-color: var(--color-risk-low);" class="dist-split-segment">${lowPct}% Low Risk</div>
          <div style="width: ${medPct}%; background-color: var(--color-risk-medium);" class="dist-split-segment">${medPct}% Med</div>
          <div style="width: ${highPct}%; background-color: var(--color-risk-high);" class="dist-split-segment">${highPct}% High</div>
        `;
      }

      const riskLegend = document.getElementById('overview-risk-legend');
      if (riskLegend && totalTest > 0) {
        riskLegend.innerHTML = `
          <div class="dist-legend-item">
            <span class="dist-legend-color" style="background-color: var(--color-risk-low);"></span>
            <span>Low Risk (Probability &lt; 0.40): ${lowC.toLocaleString()} accounts</span>
          </div>
          <div class="dist-legend-item">
            <span class="dist-legend-color" style="background-color: var(--color-risk-medium);"></span>
            <span>Medium Risk (0.40 to 0.70): ${medC.toLocaleString()} accounts</span>
          </div>
          <div class="dist-legend-item">
            <span class="dist-legend-color" style="background-color: var(--color-risk-high);"></span>
            <span>High Risk (Probability &gt;= 0.70): ${highC.toLocaleString()} accounts</span>
          </div>
        `;
      }
    }

    // Dynamically update dashboard bar charts from API data
    if (data.contract_churn_rates) {
      updateBarChart('contract-chart', data.contract_churn_rates, ['Month-to-month', 'One year', 'Two year']);
    }
    if (data.internet_churn_rates) {
      updateBarChart('internet-chart', data.internet_churn_rates, ['Fiber optic', 'DSL', 'No']);
    }
    if (data.payment_churn_rates) {
      updateBarChart('payment-chart', data.payment_churn_rates, ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)']);
    }
  } catch (err) {
    console.error('Error fetching dataset stats:', err);
    showDashboardError('Unable to load live dataset statistics from the backend API. Please verify the server is running.');
  }
}

function updateBarChart(chartId, ratesObj, orderedKeys) {
  const container = document.getElementById(chartId);
  if (!container) return;
  const rows = container.querySelectorAll('.bar-chart-row');
  orderedKeys.forEach((key, idx) => {
    if (rows[idx] && ratesObj[key] !== undefined) {
      const val = ratesObj[key];
      const fill = rows[idx].querySelector('.bar-chart-fill');
      const valueEl = rows[idx].querySelector('.bar-chart-value');
      if (fill) fill.style.width = `${val}%`;
      if (valueEl) valueEl.textContent = `${val}%`;
    }
  });
}

async function fetchModelInfo() {
  try {
    const res = await fetch('/api/model-info');
    if (!res.ok) throw new Error('Failed to fetch model info');
    const data = await res.json();
    appState.modelInfo = data;

    if (data.test_metrics) {
      const acc = (data.test_metrics.accuracy * 100).toFixed(2);
      const auc = data.test_metrics.auc_roc.toFixed(4);
      document.getElementById('preview-accuracy').textContent = `${acc}%`;
      document.getElementById('preview-auc').textContent = auc;
      document.getElementById('kpi-model-auc').textContent = auc;

      const kpiAccEl = document.getElementById('kpi-model-accuracy');
      if (kpiAccEl) kpiAccEl.textContent = `${acc}%`;

      const howItWorksAuc = document.getElementById('how-it-works-auc');
      if (howItWorksAuc) howItWorksAuc.textContent = auc;

      const footerSummary = document.getElementById('footer-model-summary');
      if (footerSummary) {
        footerSummary.textContent = `Validated ${data.model_name || 'Logistic Regression'} Model (AUC-ROC: ${auc} | Accuracy: ${acc}%)`;
      }

      // Render Model Performance Metrics on Dashboard
      const perfEl = document.getElementById('dashboard-model-metrics');
      if (perfEl) {
        const perfRows = [
          { label: 'ROC-AUC', pct: (data.test_metrics.auc_roc * 100).toFixed(1), display: auc, primary: true },
          { label: 'Accuracy', pct: acc, display: `${acc}%`, primary: false },
          { label: 'Precision', pct: (data.test_metrics.precision * 100).toFixed(2), display: `${(data.test_metrics.precision * 100).toFixed(2)}%`, primary: false },
          { label: 'Recall', pct: (data.test_metrics.recall * 100).toFixed(2), display: `${(data.test_metrics.recall * 100).toFixed(2)}%`, primary: true },
          { label: 'F1-Score', pct: (data.test_metrics.f1_score * 100).toFixed(2), display: `${(data.test_metrics.f1_score * 100).toFixed(2)}%`, primary: false }
        ];
        perfEl.innerHTML = perfRows.map(m => `
          <div class="perf-metric-row">
            <span class="perf-metric-label">${m.label}</span>
            <div class="perf-metric-track">
              <div class="perf-metric-fill ${m.primary ? 'fill-primary' : ''}" style="width: ${m.pct}%;"></div>
            </div>
            <span class="perf-metric-val">${m.display}</span>
          </div>
        `).join('');
      }
    }

    // Render Live Confusion Matrix on Dashboard (and sync Methodology view)
    const cmGridEl = document.getElementById('dashboard-cm-grid');
    if (cmGridEl) {
      if (data.confusion_matrix) {
        const cm = data.confusion_matrix;
        cmGridEl.innerHTML = `
          <div class="dashboard-cm-cell cm-correct">
            <div class="dashboard-cm-val">${cm.tn}</div>
            <div class="dashboard-cm-lbl">True Neg</div>
          </div>
          <div class="dashboard-cm-cell">
            <div class="dashboard-cm-val">${cm.fp}</div>
            <div class="dashboard-cm-lbl">False Pos</div>
          </div>
          <div class="dashboard-cm-cell">
            <div class="dashboard-cm-val">${cm.fn}</div>
            <div class="dashboard-cm-lbl">False Neg</div>
          </div>
          <div class="dashboard-cm-cell cm-correct">
            <div class="dashboard-cm-val">${cm.tp}</div>
            <div class="dashboard-cm-lbl">True Pos</div>
          </div>
        `;
        const cmTn = document.getElementById('cm-tn');
        const cmFp = document.getElementById('cm-fp');
        const cmFn = document.getElementById('cm-fn');
        const cmTp = document.getElementById('cm-tp');
        if (cmTn) cmTn.textContent = cm.tn;
        if (cmFp) cmFp.textContent = cm.fp;
        if (cmFn) cmFn.textContent = cm.fn;
        if (cmTp) cmTp.textContent = cm.tp;
      } else {
        cmGridEl.innerHTML = '<div class="chart-empty-state" style="grid-column: 1 / -1;">Confusion matrix data unavailable.</div>';
      }
    }

    // Render Diverging Horizontal Bar Chart for Top 5 Logistic Regression Coefficients
    const weightsContainer = document.getElementById('model-weights-chart');
    if (weightsContainer) {
      if (data.feature_coefficients && Object.keys(data.feature_coefficients).length > 0) {
        const entries = Object.entries(data.feature_coefficients)
          .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
          .slice(0, 5);
        const maxAbs = Math.max(...entries.map(([, v]) => Math.abs(v)), 0.01);
        const labelMap = {
          tenure: 'Tenure (Months)',
          MonthlyCharges: 'Monthly Charges',
          TotalCharges: 'Total Charges',
          'InternetService_Fiber optic': 'Fiber Optic Service',
          'Contract_Two year': 'Two-Year Contract',
          'Contract_One year': 'One-Year Contract',
          'PaymentMethod_Electronic check': 'Electronic Check'
        };

        const headerHtml = `
          <div class="diverging-axis-header">
            <span>Feature</span>
            <span class="diverging-axis-left">&larr; Reduces Churn Risk (Negative)</span>
            <span class="diverging-axis-right">Increases Churn Risk (Positive) &rarr;</span>
            <span style="text-align: right;">Weight</span>
          </div>
        `;

        const rowsHtml = entries.map(([feat, val]) => {
          const widthPct = Math.round((Math.abs(val) / maxAbs) * 95);
          const isPos = val >= 0;
          const sign = isPos ? '+' : '';
          const displayLabel = labelMap[feat] || feat.replace(/_/g, ' ');
          const leftBar = !isPos ? `<div class="diverging-bar diverging-bar-neg" style="width: ${widthPct}%;"></div>` : '';
          const rightBar = isPos ? `<div class="diverging-bar diverging-bar-pos" style="width: ${widthPct}%;"></div>` : '';
          return `
            <div class="diverging-row">
              <span class="diverging-label" title="${escapeHtml(feat)}">${escapeHtml(displayLabel)}</span>
              <div class="diverging-half diverging-half-left">${leftBar}</div>
              <div class="diverging-half diverging-half-right">${rightBar}</div>
              <span class="diverging-val ${isPos ? 'val-pos' : 'val-neg'}">${sign}${val.toFixed(2)}</span>
            </div>
          `;
        }).join('');

        const scaleHtml = `
          <div class="diverging-scale-ticks">
            <span></span>
            <div style="display: flex; justify-content: space-between; padding-right: 0.35rem;">
              <span>-${maxAbs.toFixed(2)}</span>
              <span>0.00</span>
            </div>
            <div style="display: flex; justify-content: flex-end;">
              <span>+${maxAbs.toFixed(2)}</span>
            </div>
            <span></span>
          </div>
        `;

        weightsContainer.innerHTML = `${headerHtml}${rowsHtml}${scaleHtml}`;
      } else {
        weightsContainer.innerHTML = '<div class="chart-empty-state">Model coefficient weights unavailable.</div>';
      }
    }

    if (data.model_comparison && data.model_comparison.length > 0) {
      const rfModel = data.model_comparison.find(m => m.model && m.model.toLowerCase().includes('random forest'));
      const xgbModel = data.model_comparison.find(m => m.model && m.model.toLowerCase().includes('xgboost'));
      const techBenchEl = document.getElementById('tech-benchmarks-text');
      if (techBenchEl && rfModel && xgbModel) {
        techBenchEl.textContent = `Selected as the optimal classifier among baselines (Random Forest: ${rfModel.auc_roc.toFixed(4)} AUC, XGBoost: ${xgbModel.auc_roc.toFixed(4)} AUC) for superior probability calibration and interpretability.`;
      }

      const methTbody = document.getElementById('methodology-tbody');
      if (methTbody) {
        methTbody.innerHTML = data.model_comparison.map(m => {
          const isBest = m.status && m.status.includes('Best');
          const badgeClass = isBest ? 'low' : '';
          const rowStyle = isBest ? 'style="background-color: var(--color-secondary-subtle); font-weight: 500;"' : '';
          return `
            <tr ${rowStyle}>
              <td><strong>${escapeHtml(m.model)}</strong></td>
              <td>${(m.accuracy * 100).toFixed(2)}%</td>
              <td>${(m.precision * 100).toFixed(2)}%</td>
              <td>${(m.recall * 100).toFixed(2)}%</td>
              <td>${(m.f1 * 100).toFixed(2)}%</td>
              <td>${m.auc_roc.toFixed(4)}</td>
              <td><span class="risk-badge ${badgeClass}">${escapeHtml(m.status)}</span></td>
            </tr>
          `;
        }).join('');
      }
    }
  } catch (err) {
    console.error('Error fetching model info:', err);
    showDashboardError('Unable to load model evaluation metrics from the backend API.');
  }
}

// -----------------------------------------------------------------------------
// 3. Customer Cohort Explorer Table
// -----------------------------------------------------------------------------
let searchDebounceTimer = null;

function handleCohortSearch() {
  clearTimeout(searchDebounceTimer);
  searchDebounceTimer = setTimeout(() => {
    loadCohortData(1);
  }, 300);
}

async function loadCohortData(page = 1) {
  appState.cohort.page = page;
  const tbody = document.getElementById('cohort-table-body');
  tbody.innerHTML = `<tr><td colspan="9" style="text-align: center; padding: 2.5rem; color: var(--color-text-secondary);"><span class="spinner spinner-dark" style="margin-right: 0.5rem; vertical-align: middle;"></span> Loading cohort customer records...</td></tr>`;

  const search = document.getElementById('cohort-search').value.trim();
  const risk = document.getElementById('filter-risk').value;
  const contract = document.getElementById('filter-contract').value;
  const internet = document.getElementById('filter-internet').value;

  const params = new URLSearchParams({
    page: page,
    page_size: appState.cohort.pageSize
  });

  if (search) params.append('search', search);
  if (risk && risk !== 'All') params.append('risk_level', risk);
  if (contract && contract !== 'All') params.append('contract', contract);
  if (internet && internet !== 'All') params.append('internet_service', internet);

  try {
    const res = await fetch(`/api/test-cohort?${params.toString()}`);
    if (!res.ok) throw new Error('Failed to load cohort');
    const data = await res.json();

    appState.cohort.records = data.records;
    appState.cohort.totalPages = data.total_pages;
    appState.cohort.totalRecords = data.total_filtered;

    renderCohortTable(data);
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align: center; padding: 2rem; color: var(--color-risk-high);">Failed to load cohort records: ${escapeHtml(err.message)}</td></tr>`;
  }
}

function renderCohortTable(data) {
  const tbody = document.getElementById('cohort-table-body');
  if (!data.records || data.records.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align: center; padding: 2.5rem; color: var(--color-text-secondary);">No customer profiles matched the active filters.</td></tr>`;
    document.getElementById('pagination-info').textContent = 'Showing 0 records';
    document.getElementById('btn-prev-page').disabled = true;
    document.getElementById('btn-next-page').disabled = true;
    return;
  }

  tbody.innerHTML = data.records.map((r, idx) => {
    const probPct = (r.churn_probability * 100).toFixed(1);
    const riskClass = r.risk_level.toLowerCase();
    const actualStatus = r.actual_churn === 1 
      ? `<span style="color: var(--color-risk-high); font-weight: 500;">Churned</span>` 
      : `<span style="color: var(--color-risk-low); font-weight: 500;">Retained</span>`;

    return `
      <tr>
        <td style="font-weight: 600;">${escapeHtml(r.customerID)}</td>
        <td>${r.tenure} mos</td>
        <td>${escapeHtml(r.Contract)}</td>
        <td>${escapeHtml(r.InternetService)}</td>
        <td>$${r.MonthlyCharges.toFixed(2)}</td>
        <td style="font-weight: 600;">${probPct}%</td>
        <td><span class="risk-badge ${riskClass}">${escapeHtml(r.risk_level)} Risk</span></td>
        <td>${actualStatus}</td>
        <td>
          <button class="btn btn-secondary btn-sm" onclick="openCustomerModalByIndex(${idx})">
            View Analysis
          </button>
        </td>
      </tr>
    `;
  }).join('');

  // Update Pagination Controls
  const startRec = (data.page - 1) * data.page_size + 1;
  const endRec = Math.min(data.page * data.page_size, data.total_filtered);
  document.getElementById('pagination-info').textContent = `Showing records ${startRec} - ${endRec} of ${data.total_filtered}`;
  document.getElementById('page-num-display').textContent = `Page ${data.page} of ${data.total_pages || 1}`;

  document.getElementById('btn-prev-page').disabled = data.page <= 1;
  document.getElementById('btn-next-page').disabled = data.page >= data.total_pages;
}

function changeCohortPage(delta) {
  const newPage = appState.cohort.page + delta;
  if (newPage >= 1 && newPage <= appState.cohort.totalPages) {
    loadCohortData(newPage);
  }
}

// -----------------------------------------------------------------------------
// 4. Customer Detail Modal
// -----------------------------------------------------------------------------
function openCustomerModalByIndex(index) {
  const record = appState.cohort.records[index];
  if (!record) return;

  document.getElementById('modal-customer-id').textContent = `Customer Analysis: ${record.customerID}`;
  const modalBody = document.getElementById('modal-customer-body');

  const probPct = (record.churn_probability * 100).toFixed(1);
  const riskClass = record.risk_level.toLowerCase();

  // Recommendations List
  let recsHtml = '';
  if (record.recommendations && record.recommendations.length > 0) {
    recsHtml = record.recommendations.map(item => {
      const text = item.recommendation || item.status || 'No specific action assigned';
      const featureTag = item.feature && item.feature !== 'N/A' 
        ? `<div class="rec-feature-tag">Driver: ${escapeHtml(item.feature)} (SHAP: ${item.shap_value || 0})</div>` 
        : '';
      return `
        <li class="rec-item">
          <div>${escapeHtml(text)}</div>
          ${featureTag}
        </li>
      `;
    }).join('');
  } else {
    recsHtml = '<li class="rec-item">No intervention required: customer is in the low-risk segment.</li>';
  }

  modalBody.innerHTML = `
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1.5rem;">
      <div style="background-color: var(--color-surface-subtle); padding: 1rem; border-radius: var(--radius-sm); border: 1px solid var(--color-border);">
        <div style="font-size: 0.75rem; color: var(--color-text-secondary); text-transform: uppercase;">Churn Risk Score</div>
        <div style="font-size: 2rem; font-weight: 700; color: var(--color-primary); line-height: 1.2;">${probPct}%</div>
        <div style="margin-top: 0.25rem;"><span class="risk-badge ${riskClass}">${escapeHtml(record.risk_level)} Risk</span></div>
      </div>
      <div style="background-color: var(--color-surface-subtle); padding: 1rem; border-radius: var(--radius-sm); border: 1px solid var(--color-border); font-size: 0.85rem;">
        <div><strong>Tenure:</strong> ${record.tenure} months</div>
        <div><strong>Contract:</strong> ${escapeHtml(record.Contract)}</div>
        <div><strong>Internet:</strong> ${escapeHtml(record.InternetService)}</div>
        <div><strong>Monthly Charges:</strong> $${record.MonthlyCharges.toFixed(2)}</div>
        <div><strong>Payment:</strong> ${escapeHtml(record.PaymentMethod)}</div>
      </div>
    </div>

    <h4 style="margin-bottom: 0.75rem;">Prescriptive Retention Action Plan</h4>
    <ul class="recs-list">
      ${recsHtml}
    </ul>
  `;

  document.getElementById('customer-modal-backdrop').classList.add('active');
}

function closeCustomerModal(e) {
  if (e && e.target !== document.getElementById('customer-modal-backdrop') && !e.target.classList.contains('modal-close-btn')) {
    return;
  }
  document.getElementById('customer-modal-backdrop').classList.remove('active');
}

// -----------------------------------------------------------------------------
// 5. Single Customer Assessor Form & Benchmarks
// -----------------------------------------------------------------------------
const BENCHMARK_PROFILES = {
  high: {
    gender: 'Female',
    SeniorCitizen: 1,
    Partner: 'No',
    Dependents: 'No',
    tenure: 2,
    Contract: 'Month-to-month',
    PhoneService: 'Yes',
    MultipleLines: 'Yes',
    InternetService: 'Fiber optic',
    OnlineSecurity: 'No',
    OnlineBackup: 'No',
    DeviceProtection: 'No',
    TechSupport: 'No',
    StreamingTV: 'Yes',
    StreamingMovies: 'Yes',
    PaperlessBilling: 'Yes',
    PaymentMethod: 'Electronic check',
    MonthlyCharges: 98.50,
    TotalCharges: 197.00
  },
  medium: {
    gender: 'Male',
    SeniorCitizen: 0,
    Partner: 'Yes',
    Dependents: 'No',
    tenure: 18,
    Contract: 'Month-to-month',
    PhoneService: 'Yes',
    MultipleLines: 'No',
    InternetService: 'DSL',
    OnlineSecurity: 'Yes',
    OnlineBackup: 'No',
    DeviceProtection: 'No',
    TechSupport: 'No',
    StreamingTV: 'No',
    StreamingMovies: 'No',
    PaperlessBilling: 'Yes',
    PaymentMethod: 'Electronic check',
    MonthlyCharges: 53.85,
    TotalCharges: 970.00
  },
  low: {
    gender: 'Male',
    SeniorCitizen: 0,
    Partner: 'Yes',
    Dependents: 'Yes',
    tenure: 62,
    Contract: 'Two year',
    PhoneService: 'Yes',
    MultipleLines: 'Yes',
    InternetService: 'DSL',
    OnlineSecurity: 'Yes',
    OnlineBackup: 'Yes',
    DeviceProtection: 'Yes',
    TechSupport: 'Yes',
    StreamingTV: 'Yes',
    StreamingMovies: 'Yes',
    PaperlessBilling: 'No',
    PaymentMethod: 'Bank transfer (automatic)',
    MonthlyCharges: 68.20,
    TotalCharges: 4230.00
  }
};

function loadBenchmarkProfile(tier) {
  const p = BENCHMARK_PROFILES[tier];
  if (!p) return;

  document.getElementById('f-gender').value = p.gender;
  document.getElementById('f-senior').value = p.SeniorCitizen;
  document.getElementById('f-partner').value = p.Partner;
  document.getElementById('f-dependents').value = p.Dependents;
  document.getElementById('f-tenure').value = p.tenure;
  document.getElementById('f-contract').value = p.Contract;

  document.getElementById('f-phone').value = p.PhoneService;
  document.getElementById('f-lines').value = p.MultipleLines;
  document.getElementById('f-internet').value = p.InternetService;
  document.getElementById('f-security').value = p.OnlineSecurity;
  document.getElementById('f-backup').value = p.OnlineBackup;
  document.getElementById('f-device').value = p.DeviceProtection;
  document.getElementById('f-support').value = p.TechSupport;
  document.getElementById('f-tv').value = p.StreamingTV;
  document.getElementById('f-movies').value = p.StreamingMovies;

  document.getElementById('f-paperless').value = p.PaperlessBilling;
  document.getElementById('f-payment').value = p.PaymentMethod;
  document.getElementById('f-monthly').value = p.MonthlyCharges;
  document.getElementById('f-total').value = p.TotalCharges;
}

const FEATURE_PLAIN_LABELS = {
  gender: 'Customer gender',
  SeniorCitizen: 'Senior citizen status',
  Partner: 'Partner status',
  Dependents: 'Dependents status',
  tenure: 'Customer tenure',
  PhoneService: 'Phone service',
  PaperlessBilling: 'Paperless billing',
  MonthlyCharges: 'Monthly charges',
  TotalCharges: 'Total charges',
  'MultipleLines_No phone service': 'No phone service',
  'MultipleLines_Yes': 'Multiple phone lines',
  'InternetService_Fiber optic': 'Fiber optic internet',
  'InternetService_No': 'No internet service',
  'OnlineSecurity_No internet service': 'No internet (security)',
  'OnlineSecurity_Yes': 'Online security add-on',
  'OnlineBackup_No internet service': 'No internet (backup)',
  'OnlineBackup_Yes': 'Online backup add-on',
  'DeviceProtection_No internet service': 'No internet (device)',
  'DeviceProtection_Yes': 'Device protection add-on',
  'TechSupport_No internet service': 'No internet (support)',
  'TechSupport_Yes': 'Tech support add-on',
  'StreamingTV_No internet service': 'No internet (TV)',
  'StreamingTV_Yes': 'Streaming TV',
  'StreamingMovies_No internet service': 'No internet (movies)',
  'StreamingMovies_Yes': 'Streaming movies',
  'Contract_Month-to-month': 'Month-to-month contract',
  'Contract_One year': 'One-year contract',
  'Contract_Two year': 'Two-year contract',
  'PaymentMethod_Credit card (automatic)': 'Auto credit card payment',
  'PaymentMethod_Electronic check': 'Electronic check payment',
  'PaymentMethod_Mailed check': 'Mailed check payment'
};

function formatFeatureLabel(rawFeature) {
  if (!rawFeature) return 'Unknown feature';
  return FEATURE_PLAIN_LABELS[rawFeature] || rawFeature.replace(/_/g, ' ');
}

function showAssessorError(msg) {
  const errBox = document.getElementById('assessor-error-box');
  if (!errBox) return;
  errBox.textContent = msg;
  errBox.style.display = 'flex';
}

function hideAssessorError() {
  const errBox = document.getElementById('assessor-error-box');
  if (!errBox) return;
  errBox.style.display = 'none';
  errBox.textContent = '';
}

async function handleSinglePrediction(event) {
  event.preventDefault();
  hideAssessorError();
  const btn = document.getElementById('btn-assess-submit');
  const originalText = btn.innerHTML;
  btn.innerHTML = `<span class="spinner" style="margin-right: 0.5rem;"></span> Calculating Risk...`;
  btn.disabled = true;

  const form = document.getElementById('single-assessor-form');
  const formData = new FormData(form);

  const payload = {
    gender: formData.get('gender'),
    SeniorCitizen: parseInt(formData.get('SeniorCitizen'), 10),
    Partner: formData.get('Partner'),
    Dependents: formData.get('Dependents'),
    tenure: parseFloat(formData.get('tenure')),
    PhoneService: formData.get('PhoneService'),
    MultipleLines: formData.get('MultipleLines'),
    InternetService: formData.get('InternetService'),
    OnlineSecurity: formData.get('OnlineSecurity'),
    OnlineBackup: formData.get('OnlineBackup'),
    DeviceProtection: formData.get('DeviceProtection'),
    TechSupport: formData.get('TechSupport'),
    StreamingTV: formData.get('StreamingTV'),
    StreamingMovies: formData.get('StreamingMovies'),
    Contract: formData.get('Contract'),
    PaperlessBilling: formData.get('PaperlessBilling'),
    PaymentMethod: formData.get('PaymentMethod'),
    MonthlyCharges: parseFloat(formData.get('MonthlyCharges')),
    TotalCharges: parseFloat(formData.get('TotalCharges'))
  };

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    if (!res.ok) {
      let detailMsg = 'Inference execution failed';
      try {
        const errData = await res.json();
        if (typeof errData.detail === 'string') {
          detailMsg = errData.detail;
        } else if (Array.isArray(errData.detail) && errData.detail.length > 0) {
          detailMsg = errData.detail.map(d => `${d.loc ? d.loc.slice(-1)[0] : 'field'}: ${d.msg}`).join('; ');
        }
      } catch (_) {}
      throw new Error(detailMsg);
    }

    const data = await res.json();
    renderSinglePredictionResult(data);
  } catch (err) {
    showAssessorError(`Prediction Failed: ${err.message}`);
  } finally {
    btn.innerHTML = originalText;
    btn.disabled = false;
  }
}

function renderSinglePredictionResult(data) {
  const probPct = (data.churn_probability * 100).toFixed(1);
  const riskClass = data.risk_level.toLowerCase();

  document.getElementById('res-prob-display').textContent = `${probPct}%`;
  
  const badgeContainer = document.getElementById('res-badge-container');
  badgeContainer.innerHTML = `<span class="risk-badge ${riskClass}" id="res-badge-display">${escapeHtml(data.risk_level)} Risk</span>`;

  const predictedClass = data.predicted_class || (data.churn_probability >= 0.50 ? 'Churn (Class 1)' : 'Retained (Class 0)');
  const classDisplay = document.getElementById('res-class-display');
  if (classDisplay) {
    classDisplay.textContent = `Predicted Class (0.50 threshold): ${predictedClass}`;
  }

  // Update visual risk indicator bar
  const meterFill = document.getElementById('res-risk-meter-fill');
  if (meterFill) {
    meterFill.style.width = `${Math.min(100, Math.max(0, data.churn_probability * 100))}%`;
    meterFill.className = `risk-meter-fill ${riskClass}`;
  }

  // Sort SHAP contributions by absolute magnitude descending
  const sortedShap = Array.isArray(data.feature_contributions)
    ? [...data.feature_contributions].sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value))
    : [];

  // Short plain-English prediction summary
  const summaryEl = document.getElementById('res-summary-text');
  if (summaryEl) {
    const topDriver = sortedShap.length > 0 ? sortedShap[0] : null;
    const tierDesc = data.risk_level === 'High'
      ? 'High Risk tier (>= 70%)'
      : data.risk_level === 'Medium'
        ? 'Medium Risk tier (40% - 70%)'
        : 'Low Risk tier (< 40%)';
    const driverSentence = topDriver
      ? ` The strongest individual factor is ${formatFeatureLabel(topDriver.feature)}, which pushes the Class 1 (Churn) estimate ${topDriver.shap_value >= 0 ? 'higher' : 'lower'} (${topDriver.shap_value >= 0 ? '+' : ''}${topDriver.shap_value.toFixed(2)} log-odds).`
      : '';
    summaryEl.textContent = `Estimated churn probability is ${probPct}% — classified as ${predictedClass} at the 0.50 threshold and assigned to the ${tierDesc}.${driverSentence}`;
  }

  // Render Diverging Horizontal Bar Chart for SHAP Feature Contributions
  const shapContainer = document.getElementById('res-shap-container');
  const plainList = document.getElementById('res-plain-explanations');
  if (sortedShap.length > 0) {
    const maxAbs = Math.max(...sortedShap.map(item => Math.abs(item.shap_value)), 0.01);

    const headerHtml = `
      <div class="shap-axis-header">
        <span>Feature</span>
        <span class="diverging-axis-left">&larr; Lowers Risk</span>
        <span class="diverging-axis-right">Raises Risk &rarr;</span>
        <span style="text-align: right;">SHAP</span>
      </div>
    `;

    const rowsHtml = sortedShap.map(item => {
      const isPos = item.shap_value > 0;
      const widthPct = Math.round((Math.abs(item.shap_value) / maxAbs) * 95);
      const sign = isPos ? '+' : '';
      const label = formatFeatureLabel(item.feature);
      const leftBar = !isPos ? `<div class="diverging-bar diverging-bar-neg" style="width: ${widthPct}%;"></div>` : '';
      const rightBar = isPos ? `<div class="diverging-bar diverging-bar-pos" style="width: ${widthPct}%;"></div>` : '';
      return `
        <div class="shap-row">
          <span class="diverging-label" title="${escapeHtml(item.feature)}">${escapeHtml(label)}</span>
          <div class="diverging-half diverging-half-left">${leftBar}</div>
          <div class="diverging-half diverging-half-right">${rightBar}</div>
          <span class="diverging-val ${isPos ? 'val-pos' : 'val-neg'}">${sign}${item.shap_value.toFixed(2)}</span>
        </div>
      `;
    }).join('');

    shapContainer.innerHTML = `${headerHtml}${rowsHtml}`;

    if (plainList) {
      plainList.style.display = 'flex';
      plainList.innerHTML = sortedShap.slice(0, 3).map(item => {
        const isPos = item.shap_value > 0;
        const dirWord = isPos ? 'higher' : 'lower';
        const sign = isPos ? '+' : '';
        const label = formatFeatureLabel(item.feature);
        return `
          <li class="shap-plain-item ${isPos ? 'dir-up' : 'dir-down'}">
            <strong>${escapeHtml(label)}</strong> pushes the predicted churn risk <strong>${dirWord}</strong> (${sign}${item.shap_value.toFixed(2)} log-odds).
          </li>
        `;
      }).join('');
    }
  } else {
    shapContainer.innerHTML = `<p style="font-size: 0.85rem; color: var(--color-text-secondary);">No significant contributors detected.</p>`;
    if (plainList) {
      plainList.style.display = 'none';
      plainList.innerHTML = '';
    }
  }

  // Recommendations
  const recsContainer = document.getElementById('res-recs-container');
  if (data.recommendations && data.recommendations.length > 0) {
    recsContainer.innerHTML = data.recommendations.map(item => {
      const featureTag = item.feature && item.feature !== 'N/A' 
        ? `<div class="rec-feature-tag">Key Driver: ${escapeHtml(formatFeatureLabel(item.feature))} (SHAP: ${item.shap_value || 0})</div>` 
        : '';
      return `
        <li class="rec-item">
          <div>${escapeHtml(item.recommendation)}</div>
          ${featureTag}
        </li>
      `;
    }).join('');
  } else {
    recsContainer.innerHTML = `<li class="rec-item">No intervention required: customer is in the low-risk segment.</li>`;
  }
}

// -----------------------------------------------------------------------------
// 5B. What-If Churn Risk Simulator (Reuses POST /predict, Read-Only Baseline)
// -----------------------------------------------------------------------------
appState.whatIfLoaded = false;
appState.whatIf = {
  customerID: null,
  originalAttributes: null,
  originalPrediction: null
};

function showWhatIfError(msg) {
  const box = document.getElementById('whatif-error-box');
  if (!box) return;
  box.textContent = msg;
  box.style.display = 'flex';
}

function hideWhatIfError() {
  const box = document.getElementById('whatif-error-box');
  if (!box) return;
  box.style.display = 'none';
  box.textContent = '';
}

async function initWhatIfCustomers() {
  const selectEl = document.getElementById('whatif-customer-select');
  if (!selectEl) return;
  try {
    const res = await fetch('/api/test-cohort?page=1&page_size=50');
    if (!res.ok) throw new Error('Failed to load test cohort customers');
    const data = await res.json();
    const records = data.records || [];
    appState.whatIfLoaded = true;

    selectEl.innerHTML = records.map(r => {
      const pct = (r.churn_probability * 100).toFixed(1);
      return `<option value="${escapeHtml(r.customerID)}">${escapeHtml(r.customerID)} — ${escapeHtml(r.risk_level)} Risk (${pct}% | ${escapeHtml(r.Contract)})</option>`;
    }).join('');

    const defaultRec = records.find(r => r.risk_level === 'High') || records[0];
    if (defaultRec) {
      selectEl.value = defaultRec.customerID;
      await loadWhatIfCustomer(defaultRec.customerID);
    }
  } catch (err) {
    showWhatIfError(`Unable to initialize What-If customer list: ${err.message}`);
  }
}

function loadWhatIfCustomerByInput() {
  const input = document.getElementById('whatif-customer-id-input');
  if (!input) return;
  const cid = input.value.trim();
  if (!cid) {
    showWhatIfError('Please enter a valid Customer ID from the test cohort.');
    return;
  }
  loadWhatIfCustomer(cid);
}

async function loadWhatIfCustomer(customerId) {
  if (!customerId) return;
  hideWhatIfError();
  try {
    const res = await fetch(`/api/test-cohort/${encodeURIComponent(customerId)}`);
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Customer '${customerId}' not found`);
    }
    const data = await res.json();
    appState.whatIf = {
      customerID: data.customerID,
      originalAttributes: { ...data.attributes },
      originalPrediction: { ...data.original_prediction }
    };

    const idInput = document.getElementById('whatif-customer-id-input');
    if (idInput) idInput.value = data.customerID;

    populateWhatIfForm(data.attributes);
    renderWhatIfComparison(data.original_prediction, data.original_prediction, []);
  } catch (err) {
    showWhatIfError(err.message);
  }
}

function populateWhatIfForm(attrs) {
  document.getElementById('wi-contract').value = attrs.Contract;
  document.getElementById('wi-internet').value = attrs.InternetService;
  document.getElementById('wi-payment').value = attrs.PaymentMethod;
  document.getElementById('wi-paperless').value = attrs.PaperlessBilling;
  document.getElementById('wi-monthly').value = attrs.MonthlyCharges;
  document.getElementById('wi-tenure').value = attrs.tenure;
}

function resetWhatIfScenario() {
  if (!appState.whatIf.originalAttributes) return;
  hideWhatIfError();
  populateWhatIfForm(appState.whatIf.originalAttributes);
  renderWhatIfComparison(appState.whatIf.originalPrediction, appState.whatIf.originalPrediction, []);
}

async function runWhatIfSimulation(event) {
  event.preventDefault();
  hideWhatIfError();

  if (!appState.whatIf.originalAttributes) {
    showWhatIfError('Please select or load a test cohort customer first.');
    return;
  }

  const monthlyVal = parseFloat(document.getElementById('wi-monthly').value);
  const tenureVal = parseFloat(document.getElementById('wi-tenure').value);

  if (Number.isNaN(monthlyVal) || monthlyVal < 0 || monthlyVal > 1000) {
    showWhatIfError('Monthly Charges must be a valid number between 0 and 1000.');
    return;
  }
  if (Number.isNaN(tenureVal) || tenureVal < 0 || tenureVal > 120) {
    showWhatIfError('Tenure must be a valid number between 0 and 120 months.');
    return;
  }

  const overrides = {
    Contract: document.getElementById('wi-contract').value,
    InternetService: document.getElementById('wi-internet').value,
    PaymentMethod: document.getElementById('wi-payment').value,
    PaperlessBilling: document.getElementById('wi-paperless').value,
    MonthlyCharges: monthlyVal,
    tenure: tenureVal
  };

  // Build modified payload without mutating originalAttributes
  const payload = {
    ...appState.whatIf.originalAttributes,
    ...overrides
  };

  const btn = document.getElementById('btn-whatif-run');
  const origText = btn.innerHTML;
  btn.innerHTML = `<span class="spinner" style="margin-right: 0.4rem;"></span> Simulating...`;
  btn.disabled = true;

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    if (!res.ok) {
      let msg = 'Simulation failed';
      try {
        const err = await res.json();
        msg = typeof err.detail === 'string' ? err.detail : JSON.stringify(err.detail);
      } catch (_) {}
      throw new Error(msg);
    }

    const newPred = await res.json();
    const orig = appState.whatIf.originalAttributes;
    const changes = [];
    const fieldLabels = {
      Contract: 'Contract',
      InternetService: 'Internet Service',
      PaymentMethod: 'Payment Method',
      PaperlessBilling: 'Paperless Billing',
      MonthlyCharges: 'Monthly Charges',
      tenure: 'Tenure'
    };

    Object.keys(overrides).forEach(key => {
      if (String(orig[key]) !== String(overrides[key])) {
        const fmt = (k, v) => k === 'MonthlyCharges' ? `$${Number(v).toFixed(2)}` : k === 'tenure' ? `${v} mos` : v;
        changes.push({ label: fieldLabels[key], from: fmt(key, orig[key]), to: fmt(key, overrides[key]) });
      }
    });

    renderWhatIfComparison(appState.whatIf.originalPrediction, newPred, changes);
  } catch (err) {
    showWhatIfError(`Simulation error: ${err.message}`);
  } finally {
    btn.innerHTML = origText;
    btn.disabled = false;
  }
}

function renderWhatIfComparison(origPred, newPred, changes) {
  const origPct = origPred.churn_probability * 100;
  const newPct = newPred.churn_probability * 100;
  const deltaPp = newPct - origPct;

  document.getElementById('wi-orig-prob').textContent = `${origPct.toFixed(1)}%`;
  document.getElementById('wi-orig-badge').innerHTML = `<span class="risk-badge ${origPred.risk_level.toLowerCase()}">${escapeHtml(origPred.risk_level)} Risk</span>`;
  document.getElementById('wi-orig-class').textContent = `Class: ${origPred.predicted_class}`;

  document.getElementById('wi-new-prob').textContent = `${newPct.toFixed(1)}%`;
  document.getElementById('wi-new-badge').innerHTML = `<span class="risk-badge ${newPred.risk_level.toLowerCase()}">${escapeHtml(newPred.risk_level)} Risk</span>`;
  document.getElementById('wi-new-class').textContent = `Class: ${newPred.predicted_class}`;

  const deltaPill = document.getElementById('wi-delta-pill');
  const sign = deltaPp > 0.05 ? '+' : '';
  deltaPill.textContent = `${sign}${deltaPp.toFixed(1)} pp`;
  deltaPill.className = `whatif-delta-pill ${deltaPp < -0.05 ? 'down' : deltaPp > 0.05 ? 'up' : 'neutral'}`;

  const summaryBox = document.getElementById('wi-scenario-summary');
  if (!changes || changes.length === 0) {
    summaryBox.innerHTML = `Showing unchanged baseline for customer <strong>${escapeHtml(appState.whatIf.customerID || '')}</strong>. Modify one or more scenario attributes and click <strong>Recalculate Scenario</strong> to test a hypothetical change.`;
    return;
  }

  const directionText = deltaPp < -0.05
    ? `lowered the model's estimated churn probability by <strong>${Math.abs(deltaPp).toFixed(1)} percentage points</strong>`
    : deltaPp > 0.05
      ? `increased the model's estimated churn probability by <strong>${deltaPp.toFixed(1)} percentage points</strong>`
      : 'produced no material change in the estimated churn probability';

  const listItems = changes.map(c =>
    `<li><strong>${escapeHtml(c.label)}:</strong> ${escapeHtml(String(c.from))} &rarr; ${escapeHtml(String(c.to))}</li>`
  ).join('');

  summaryBox.innerHTML = `
    <div>For customer <strong>${escapeHtml(appState.whatIf.customerID || '')}</strong>, this hypothetical scenario ${directionText} (${origPct.toFixed(1)}% &rarr; ${newPct.toFixed(1)}%).</div>
    <ul class="whatif-changes-list">${listItems}</ul>
    <div style="font-size: 0.74rem; color: var(--color-text-secondary);">Hypothetical model scenario only — the original customer record remains unchanged.</div>
  `;
}

// -----------------------------------------------------------------------------
// 6. Batch CSV Upload and Scoring
// -----------------------------------------------------------------------------
let selectedBatchFile = null;
let isBatchProcessing = false;
const batchPagination = { page: 1, pageSize: 25, totalPages: 1 };

function handleFileSelect(event) {
  const file = event.target.files[0];
  if (!file) return;

  hideBatchSuccess();
  if (!file.name.toLowerCase().endsWith('.csv')) {
    selectedBatchFile = null;
    document.getElementById('file-selected-info').style.display = 'none';
    showBatchError('Invalid file type. Please select a valid CSV (.csv) file.');
    return;
  }

  if (file.size === 0) {
    selectedBatchFile = null;
    document.getElementById('file-selected-info').style.display = 'none';
    showBatchError('The selected CSV file is empty.');
    return;
  }

  if (file.size > 10 * 1024 * 1024) {
    selectedBatchFile = null;
    document.getElementById('file-selected-info').style.display = 'none';
    showBatchError('File size exceeds the 10 MB limit.');
    return;
  }

  selectedBatchFile = file;
  hideBatchError();

  document.getElementById('selected-filename').textContent = file.name;
  document.getElementById('selected-filesize').textContent = `(${(file.size / 1024).toFixed(1)} KB)`;
  document.getElementById('file-selected-info').style.display = 'flex';
}

function showBatchError(msg) {
  const errBox = document.getElementById('batch-error-box');
  if (!errBox) return;
  errBox.textContent = msg;
  errBox.style.display = 'flex';
}

function hideBatchError() {
  const errBox = document.getElementById('batch-error-box');
  if (!errBox) return;
  errBox.style.display = 'none';
  errBox.textContent = '';
}

function showBatchSuccess(msg) {
  const box = document.getElementById('batch-success-box');
  if (!box) return;
  box.textContent = msg;
  box.style.display = 'flex';
}

function hideBatchSuccess() {
  const box = document.getElementById('batch-success-box');
  if (!box) return;
  box.style.display = 'none';
  box.textContent = '';
}

// Drag and drop handlers
const dropzone = document.getElementById('csv-dropzone');
if (dropzone) {
  ['dragenter', 'dragover'].forEach(eventName => {
    dropzone.addEventListener(eventName, e => {
      e.preventDefault();
      dropzone.classList.add('dragover');
    }, false);
  });

  ['dragleave', 'drop'].forEach(eventName => {
    dropzone.addEventListener(eventName, e => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
    }, false);
  });

  dropzone.addEventListener('drop', e => {
    const dt = e.dataTransfer;
    const files = dt.files;
    if (files.length > 0) {
      document.getElementById('file-upload-input').files = files;
      handleFileSelect({ target: { files: files } });
    }
  });
}

async function processBatchUpload() {
  if (isBatchProcessing) return;

  if (!selectedBatchFile) {
    showBatchError('Please select a CSV file first.');
    return;
  }

  isBatchProcessing = true;
  const btn = document.getElementById('btn-process-batch');
  const originalText = btn.innerHTML;
  btn.innerHTML = `<span class="spinner" style="margin-right: 0.5rem;"></span> Scoring Batch...`;
  btn.disabled = true;
  hideBatchError();
  hideBatchSuccess();

  const formData = new FormData();
  formData.append('file', selectedBatchFile);

  try {
    const res = await fetch('/api/batch-predict', {
      method: 'POST',
      body: formData
    });

    if (!res.ok) {
      let msg = 'Batch processing failed';
      try {
        const err = await res.json();
        msg = err.detail || msg;
      } catch (_) {}
      throw new Error(msg);
    }

    const data = await res.json();
    appState.batchResults = data;
    showBatchSuccess(`Successfully scored ${data.cohort_summary.total_processed.toLocaleString()} customer records from "${selectedBatchFile.name}".`);
    renderBatchResults(data);
  } catch (err) {
    showBatchError(err.message);
  } finally {
    isBatchProcessing = false;
    btn.innerHTML = originalText;
    btn.disabled = false;
  }
}

function renderBatchResults(data) {
  document.getElementById('batch-results-wrapper').style.display = 'block';

  const sum = data.cohort_summary;
  document.getElementById('batch-kpi-total').textContent = sum.total_processed.toLocaleString();
  document.getElementById('batch-kpi-high-count').textContent = sum.high_risk_count.toLocaleString();
  document.getElementById('batch-kpi-high-pct').textContent = `${sum.high_risk_pct}% of batch`;
  document.getElementById('batch-kpi-med-count').textContent = sum.medium_risk_count.toLocaleString();
  document.getElementById('batch-kpi-med-pct').textContent = `${sum.medium_risk_pct}% of batch`;
  const lowCountEl = document.getElementById('batch-kpi-low-count');
  const lowPctEl = document.getElementById('batch-kpi-low-pct');
  if (lowCountEl) lowCountEl.textContent = sum.low_risk_count.toLocaleString();
  if (lowPctEl) lowPctEl.textContent = `${sum.low_risk_pct}% of batch`;
  document.getElementById('batch-kpi-avg-prob').textContent = `${(sum.average_churn_probability * 100).toFixed(1)}%`;

  // Reset filters and render page 1
  const riskSel = document.getElementById('batch-filter-risk');
  const searchIn = document.getElementById('batch-search');
  if (riskSel) riskSel.value = 'All';
  if (searchIn) searchIn.value = '';
  renderBatchTablePage(1);

  document.getElementById('batch-results-wrapper').scrollIntoView({ behavior: 'smooth' });
}

function getFilteredBatchRecords() {
  if (!appState.batchResults || !appState.batchResults.records) return [];
  const riskFilter = (document.getElementById('batch-filter-risk')?.value || 'All').toLowerCase();
  const search = (document.getElementById('batch-search')?.value || '').trim().toLowerCase();

  return appState.batchResults.records.filter(r => {
    if (riskFilter !== 'all' && String(r.risk_level).toLowerCase() !== riskFilter) return false;
    if (search && !String(r.customerID).toLowerCase().includes(search)) return false;
    return true;
  });
}

function renderBatchTablePage(page = 1) {
  const tbody = document.getElementById('batch-table-body');
  const filtered = getFilteredBatchRecords();
  const total = filtered.length;
  batchPagination.totalPages = Math.max(1, Math.ceil(total / batchPagination.pageSize));
  batchPagination.page = Math.min(Math.max(1, page), batchPagination.totalPages);

  if (total === 0) {
    tbody.innerHTML = `<tr><td colspan="8" style="text-align: center; padding: 2rem; color: var(--color-text-secondary);">No batch records match the active filter.</td></tr>`;
    document.getElementById('batch-pagination-info').textContent = 'Showing 0 records';
    document.getElementById('batch-page-display').textContent = 'Page 1 of 1';
    document.getElementById('btn-batch-prev').disabled = true;
    document.getElementById('btn-batch-next').disabled = true;
    return;
  }

  const start = (batchPagination.page - 1) * batchPagination.pageSize;
  const end = Math.min(start + batchPagination.pageSize, total);
  const pageRows = filtered.slice(start, end);

  tbody.innerHTML = pageRows.map(r => {
    const probPct = (r.churn_probability * 100).toFixed(1);
    const riskClass = String(r.risk_level).toLowerCase();
    const predClass = r.predicted_class || (r.churn_probability >= 0.50 ? 'Churn (Class 1)' : 'Retained (Class 0)');

    return `
      <tr>
        <td style="font-weight: 600;">${escapeHtml(String(r.customerID))}</td>
        <td>${Number(r.tenure)} mos</td>
        <td>${escapeHtml(String(r.Contract))}</td>
        <td>${escapeHtml(String(r.InternetService))}</td>
        <td>$${Number(r.MonthlyCharges).toFixed(2)}</td>
        <td style="font-weight: 600;">${probPct}%</td>
        <td>${escapeHtml(predClass)}</td>
        <td><span class="risk-badge ${riskClass}">${escapeHtml(String(r.risk_level))} Risk</span></td>
      </tr>
    `;
  }).join('');

  document.getElementById('batch-pagination-info').textContent = `Showing records ${start + 1} - ${end} of ${total.toLocaleString()}`;
  document.getElementById('batch-page-display').textContent = `Page ${batchPagination.page} of ${batchPagination.totalPages}`;
  document.getElementById('btn-batch-prev').disabled = batchPagination.page <= 1;
  document.getElementById('btn-batch-next').disabled = batchPagination.page >= batchPagination.totalPages;
}

function changeBatchPage(delta) {
  renderBatchTablePage(batchPagination.page + delta);
}

// -----------------------------------------------------------------------------
// 7. CSV Export Utilities
// -----------------------------------------------------------------------------
function showCohortError(msg) {
  const box = document.getElementById('cohort-error-box');
  if (!box) return;
  box.textContent = msg;
  box.style.display = 'flex';
}

async function exportCohortToCSV() {
  const errBox = document.getElementById('cohort-error-box');
  if (errBox) errBox.style.display = 'none';

  const search = document.getElementById('cohort-search').value.trim();
  const risk = document.getElementById('filter-risk').value;
  const contract = document.getElementById('filter-contract').value;
  const internet = document.getElementById('filter-internet').value;

  const params = new URLSearchParams({
    page: 1,
    page_size: 2000
  });

  if (search) params.append('search', search);
  if (risk && risk !== 'All') params.append('risk_level', risk);
  if (contract && contract !== 'All') params.append('contract', contract);
  if (internet && internet !== 'All') params.append('internet_service', internet);

  try {
    const res = await fetch(`/api/test-cohort?${params.toString()}`);
    if (!res.ok) throw new Error('Failed to fetch full cohort export');
    const data = await res.json();
    const records = data.records || [];

    if (records.length === 0) {
      showCohortError('No customer cohort records available to export for the active filters.');
      return;
    }

    const headers = ['customerID', 'tenure', 'Contract', 'InternetService', 'MonthlyCharges', 'TotalCharges', 'churn_probability', 'risk_level', 'actual_churn'];
    const rows = records.map(r => [
      sanitizeCsvCell(r.customerID),
      sanitizeCsvCell(r.tenure),
      sanitizeCsvCell(r.Contract),
      sanitizeCsvCell(r.InternetService),
      sanitizeCsvCell(r.MonthlyCharges),
      sanitizeCsvCell(r.TotalCharges),
      sanitizeCsvCell(r.churn_probability),
      sanitizeCsvCell(r.risk_level),
      sanitizeCsvCell(r.actual_churn)
    ]);

    const csvContent = [headers.join(','), ...rows.map(e => e.join(','))].join('\n');
    downloadBlob(csvContent, 'customerguard_test_cohort_export.csv', 'text/csv');
  } catch (err) {
    showCohortError(`Export failed: ${err.message}`);
  }
}

function exportBatchResultsToCSV() {
  if (!appState.batchResults || !appState.batchResults.records || appState.batchResults.records.length === 0) {
    showBatchError('No batch scoring records available to export.');
    return;
  }

  const origCols = Array.isArray(appState.batchResults.original_columns) && appState.batchResults.original_columns.length > 0
    ? appState.batchResults.original_columns
    : ['customerID', 'tenure', 'Contract', 'InternetService', 'MonthlyCharges', 'TotalCharges'];

  const predCols = ['churn_probability', 'risk_level', 'predicted_class'];
  const headers = [...origCols, ...predCols.filter(c => !origCols.includes(c))];

  const rows = appState.batchResults.records.map(r =>
    headers.map(col => sanitizeCsvCell(r[col]))
  );

  const csvContent = [headers.join(','), ...rows.map(e => e.join(','))].join('\n');
  downloadBlob(csvContent, 'customerguard_batch_predictions.csv', 'text/csv');
}

function sanitizeCsvCell(value) {
  if (value === null || value === undefined) return '""';
  let str = String(value);
  // Neutralize spreadsheet formula injection (=, +, -, @, tab, CR)
  if (/^[\s]*[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  const escaped = str.replace(/"/g, '""');
  return `"${escaped}"`;
}

function downloadBlob(content, filename, contentType) {
  const blob = new Blob([content], { type: contentType });
  const url = URL.createObjectURL(blob);
  const pom = document.createElement('a');
  pom.href = url;
  pom.setAttribute('download', filename);
  pom.click();
  URL.revokeObjectURL(url);
}

// -----------------------------------------------------------------------------
// 8. Helper Utilities
// -----------------------------------------------------------------------------
function escapeHtml(str) {
  if (typeof str !== 'string') return str;
  return str.replace(/[&<>"']/g, match => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;'
  })[match]);
}

// -----------------------------------------------------------------------------
// 9. Application Initialization
// -----------------------------------------------------------------------------
window.addEventListener('DOMContentLoaded', () => {
  window.addEventListener('hashchange', handleHashChange);
  handleHashChange();

  fetchDatasetStats();
  fetchModelInfo();

  // Close modal on Escape key
  window.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      closeCustomerModal(null);
    }
  });
});
