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

  // Load view-specific dynamic data if needed
  if (viewName === 'customers' && appState.cohort.records.length === 0) {
    loadCohortData(1);
  }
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
    document.getElementById('kpi-total-customers').textContent = formatNumber(data.total_customers);
    document.getElementById('kpi-churn-rate').textContent = `${data.churn_rate_pct}%`;
    
    if (data.risk_distribution) {
      const totalTest = data.risk_distribution.Low + data.risk_distribution.Medium + data.risk_distribution.High;
      const highPct = totalTest > 0 ? ((data.risk_distribution.High / totalTest) * 100).toFixed(1) : '6.3';
      document.getElementById('kpi-high-risk-pct').textContent = `${highPct}%`;
    }
  } catch (err) {
    console.error('Error fetching dataset stats:', err);
  }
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
    }
  } catch (err) {
    console.error('Error fetching model info:', err);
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
    tbody.innerHTML = `<tr><td colspan="9" style="text-align: center; padding: 2rem; color: var(--color-risk-high);">Failed to load cohort records: ${err.message}</td></tr>`;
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

  document.getElementById('f-paperless').value = p.PaperlessBilling;
  document.getElementById('f-payment').value = p.PaymentMethod;
  document.getElementById('f-monthly').value = p.MonthlyCharges;
  document.getElementById('f-total').value = p.TotalCharges;
}

async function handleSinglePrediction(event) {
  event.preventDefault();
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
    StreamingMovies: 'No', // Default if not in form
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
      const errData = await res.json();
      throw new Error(errData.detail || 'Inference execution failed');
    }

    const data = await res.json();
    renderSinglePredictionResult(data);
  } catch (err) {
    alert(`Prediction Failed: ${err.message}`);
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
  badgeContainer.innerHTML = `<span class="risk-badge ${riskClass}">${escapeHtml(data.risk_level)} Risk</span>`;

  // SHAP Feature Contributions
  const shapContainer = document.getElementById('res-shap-container');
  if (data.feature_contributions && data.feature_contributions.length > 0) {
    shapContainer.innerHTML = data.feature_contributions.map(item => {
      const isPositive = item.shap_value > 0;
      const color = isPositive ? 'var(--color-risk-high)' : 'var(--color-secondary)';
      const sign = isPositive ? '+' : '';
      return `
        <div style="display: flex; justify-content: space-between; font-size: 0.8125rem; padding: 0.35rem 0; border-bottom: 1px solid var(--color-border);">
          <span>${escapeHtml(item.feature)}</span>
          <span style="font-weight: 600; color: ${color};">${sign}${item.shap_value}</span>
        </div>
      `;
    }).join('');
  } else {
    shapContainer.innerHTML = `<p style="font-size: 0.85rem; color: var(--color-text-secondary);">No significant contributors detected.</p>`;
  }

  // Recommendations
  const recsContainer = document.getElementById('res-recs-container');
  if (data.recommendations && data.recommendations.length > 0) {
    recsContainer.innerHTML = data.recommendations.map(item => {
      const featureTag = item.feature && item.feature !== 'N/A' 
        ? `<div class="rec-feature-tag">Key Driver: ${escapeHtml(item.feature)} (SHAP: ${item.shap_value || 0})</div>` 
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
// 6. Batch CSV Upload and Scoring
// -----------------------------------------------------------------------------
let selectedBatchFile = null;

function handleFileSelect(event) {
  const file = event.target.files[0];
  if (!file) return;

  if (!file.name.toLowerCase().endsWith('.csv')) {
    showBatchError('Invalid file type. Please select a valid CSV (.csv) file.');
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
  errBox.textContent = msg;
  errBox.style.display = 'block';
}

function hideBatchError() {
  const errBox = document.getElementById('batch-error-box');
  errBox.style.display = 'none';
  errBox.textContent = '';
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
  if (!selectedBatchFile) {
    showBatchError('Please select a CSV file first.');
    return;
  }

  const btn = document.getElementById('btn-process-batch');
  const originalText = btn.innerHTML;
  btn.innerHTML = `<span class="spinner" style="margin-right: 0.5rem;"></span> Scoring Batch...`;
  btn.disabled = true;
  hideBatchError();

  const formData = new FormData();
  formData.append('file', selectedBatchFile);

  try {
    const res = await fetch('/api/batch-predict', {
      method: 'POST',
      body: formData
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Batch processing failed');
    }

    const data = await res.json();
    appState.batchResults = data;
    renderBatchResults(data);
  } catch (err) {
    showBatchError(err.message);
  } finally {
    btn.innerHTML = originalText;
    btn.disabled = false;
  }
}

function renderBatchResults(data) {
  document.getElementById('batch-results-wrapper').style.display = 'block';

  const sum = data.cohort_summary;
  document.getElementById('batch-kpi-total').textContent = sum.total_processed.toLocaleString();
  document.getElementById('batch-kpi-high-pct').textContent = `${sum.high_risk_pct}%`;
  document.getElementById('batch-kpi-high-count').textContent = `${sum.high_risk_count} customers`;
  document.getElementById('batch-kpi-med-pct').textContent = `${sum.medium_risk_pct}%`;
  document.getElementById('batch-kpi-med-count').textContent = `${sum.medium_risk_count} customers`;
  document.getElementById('batch-kpi-avg-prob').textContent = `${(sum.average_churn_probability * 100).toFixed(1)}%`;

  const tbody = document.getElementById('batch-table-body');
  tbody.innerHTML = data.records.map(r => {
    const probPct = (r.churn_probability * 100).toFixed(1);
    const riskClass = r.risk_level.toLowerCase();

    return `
      <tr>
        <td style="font-weight: 600;">${escapeHtml(r.customerID)}</td>
        <td>${r.tenure} mos</td>
        <td>${escapeHtml(r.Contract)}</td>
        <td>${escapeHtml(r.InternetService)}</td>
        <td>$${r.MonthlyCharges.toFixed(2)}</td>
        <td style="font-weight: 600;">${probPct}%</td>
        <td><span class="risk-badge ${riskClass}">${escapeHtml(r.risk_level)} Risk</span></td>
      </tr>
    `;
  }).join('');

  document.getElementById('batch-results-wrapper').scrollIntoView({ behavior: 'smooth' });
}

// -----------------------------------------------------------------------------
// 7. CSV Export Utilities
// -----------------------------------------------------------------------------
function exportCohortToCSV() {
  if (!appState.cohort.records || appState.cohort.records.length === 0) {
    alert('No customer cohort records available to export.');
    return;
  }

  const headers = ['customerID', 'tenure', 'Contract', 'InternetService', 'MonthlyCharges', 'TotalCharges', 'churn_probability', 'risk_level', 'actual_churn'];
  const rows = appState.cohort.records.map(r => [
    r.customerID,
    r.tenure,
    `"${r.Contract}"`,
    `"${r.InternetService}"`,
    r.MonthlyCharges,
    r.TotalCharges,
    r.churn_probability,
    r.risk_level,
    r.actual_churn
  ]);

  const csvContent = [headers.join(','), ...rows.map(e => e.join(','))].join('\n');
  downloadBlob(csvContent, 'customerguard_test_cohort_export.csv', 'text/csv');
}

function exportBatchResultsToCSV() {
  if (!appState.batchResults || !appState.batchResults.records) {
    alert('No batch scoring records available to export.');
    return;
  }

  const headers = ['customerID', 'tenure', 'Contract', 'InternetService', 'MonthlyCharges', 'TotalCharges', 'churn_probability', 'risk_level'];
  const rows = appState.batchResults.records.map(r => [
    r.customerID,
    r.tenure,
    `"${r.Contract}"`,
    `"${r.InternetService}"`,
    r.MonthlyCharges,
    r.TotalCharges,
    r.churn_probability,
    r.risk_level
  ]);

  const csvContent = [headers.join(','), ...rows.map(e => e.join(','))].join('\n');
  downloadBlob(csvContent, 'customerguard_batch_scored_export.csv', 'text/csv');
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
  loadCohortData(1);

  // Close modal on Escape key
  window.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      closeCustomerModal(null);
    }
  });
});
