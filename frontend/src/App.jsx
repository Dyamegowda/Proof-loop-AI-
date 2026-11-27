import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Award,
  Bell,
  CheckCircle2,
  ChevronRight,
  Database,
  Download,
  FileText,
  FlaskConical,
  Layers,
  LogOut,
  PauseCircle,
  Play,
  RefreshCw,
  RotateCcw,
  Scale,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
  TrendingUp,
  Upload,
  UserCheck,
  XCircle,
} from 'lucide-react';
import { api, setPublisherSession } from './api';
import {
  BootstrapCIChart,
  CalibrationCurveChart,
  EValueTrajectoryChart,
  FoldDeltaDistributionChart,
  NoiseCurveChart,
  ReliabilityGauge,
  SeedComparisonChart,
  SparklineAreaChart,
} from './components/Charts';
import { HashLedgerPanel } from './components/HashLedgerPanel';
import { KnowledgeGraphView } from './components/KnowledgeGraphView';
import { PublisherLogin } from './components/PublisherLogin';

const MODELS = [
  { id: 'logistic_regression', label: 'Logistic Regression / Ridge Linear Baseline' },
  { id: 'random_forest', label: 'Random Forest (100 Trees)' },
  { id: 'extra_trees', label: 'Extra Trees Ensemble' },
  { id: 'gradient_boosting', label: 'Gradient Boosting Ensemble' },
  { id: 'hist_gradient_boosting', label: 'Histogram Gradient Boosting' },
  { id: 'svm', label: 'Support Vector Machine (RBF Kernel)' },
  { id: 'knn', label: 'k-Nearest Neighbors (k=7)' },
  { id: 'decision_tree', label: 'Decision Tree (Depth=5)' },
  { id: 'naive_bayes', label: 'Gaussian Naive Bayes / Bayesian Ridge' },
  { id: 'mlp', label: 'Multi-Layer Perceptron (Neural Net)' },
];

const CLASSIFICATION_METRICS = [
  { id: 'accuracy', label: 'Accuracy' },
  { id: 'balanced_accuracy', label: 'Balanced Accuracy' },
  { id: 'f1_score', label: 'F1-Score' },
  { id: 'roc_auc', label: 'ROC-AUC' },
];

const REGRESSION_METRICS = [
  { id: 'r2_score', label: 'R² Score (Variance Explained)' },
  { id: 'neg_rmse', label: 'Negative RMSE (-RMSE)' },
  { id: 'neg_mae', label: 'Negative MAE (-MAE)' },
];

const STORAGE_PUB_KEY = 'proofloop_publisher_session';

function VerdictBadge({ verdict }) {
  if (verdict === 'SUPPORTED') {
    return (
      <span className="badge badge-supported">
        <CheckCircle2 size={13} /> SUPPORTED
      </span>
    );
  }
  if (verdict === 'FALSIFIED') {
    return (
      <span className="badge badge-falsified">
        <XCircle size={13} /> FALSIFIED
      </span>
    );
  }
  return (
    <span className="badge badge-inconclusive">
      <AlertTriangle size={13} /> INCONCLUSIVE
    </span>
  );
}

export default function App() {
  const [publisher, setPublisher] = useState(() => {
    try {
      const saved = localStorage.getItem(STORAGE_PUB_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        setPublisherSession(parsed);
        return parsed;
      }
      return null;
    } catch {
      return null;
    }
  });

  const [activePage, setActivePage] = useState('dashboard'); // dashboard | testing | results | benchmark
  const [resultSubTab, setResultSubTab] = useState('verdict'); // verdict | audits | stats | provenance | reports
  const [activeDatasetId, setActiveDatasetId] = useState('diabetes_clinical');

  const [dashboard, setDashboard] = useState(null);
  const [datasets, setDatasets] = useState([]);
  const [selectedExp, setSelectedExp] = useState(null);
  const [loading, setLoading] = useState(false);
  const [runningExp, setRunningExp] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [showTooltips, setShowTooltips] = useState(true);

  const [nlQuery, setNlQuery] = useState(
    'Random Forest outperforms Logistic Regression at predicting diabetes risk'
  );
  const [form, setForm] = useState({
    statement: 'Random Forest outperforms Logistic Regression at predicting clinical diabetes risk.',
    task_type: 'classification',
    baseline_model: 'logistic_regression',
    challenger_model: 'random_forest',
    dataset_name: 'diabetes_clinical',
    target_metric: 'accuracy',
    expected_margin: 0.015,
    project_id: publisher?.default_project_id || 'PROJ-CORE-01',
    inject_leakage: false,
    noise_level: 0.0,
    imbalance_ratio: '',
    group_leakage: false,
    temporal_leakage: false,
    auto_remediate: true,
    review_before_remediate: false,
    auto_tune: false,
    bayes_opt: false,
    tree_search: false,
  });

  const [newProjName, setNewProjName] = useState('');
  const [creatingProj, setCreatingProj] = useState(false);

  const [inspectLeakage, setInspectLeakage] = useState(false);
  const [datasetInfo, setDatasetInfo] = useState(null);

  const [benchmarkData, setBenchmarkData] = useState(null);
  const [runningBench, setRunningBench] = useState(false);

  const [recommendation, setRecommendation] = useState(null);
  const [loadingRec, setLoadingRec] = useState(false);
  const [knowledgeGraph, setKnowledgeGraph] = useState(null);
  const [kgScopeAll, setKgScopeAll] = useState(false);
  const [replayResult, setReplayResult] = useState(null);
  const [replaying, setReplaying] = useState(false);
  const [humanRationale, setHumanRationale] = useState('');
  const [submittingHuman, setSubmittingHuman] = useState(false);
  const [interveneCols, setInterveneCols] = useState([]);
  const [interveneDedupe, setInterveneDedupe] = useState(false);

  const recentList = dashboard?.recent_experiments || [];
  const datasetExperiments = recentList.filter((e) => e.dataset?.key === activeDatasetId);
  const activeDatasetMeta = datasets.find((d) => d.id === activeDatasetId);

  const currentResultExp =
    selectedExp && selectedExp.dataset?.key === activeDatasetId
      ? selectedExp
      : datasetExperiments[0] || null;

  const loadAll = async (preferredDatasetId = activeDatasetId) => {
    setLoading(true);
    setError('');
    try {
      const [dash, ds] = await Promise.all([api.getDashboard(), api.getDatasets()]);
      setDashboard(dash);
      const dsList = ds.datasets || [];
      setDatasets(dsList);

      const exps = dash.recent_experiments || [];
      const validIds = new Set(dsList.map((d) => d.id));
      let nextDsId = preferredDatasetId;
      if (dsList.length > 0 && !validIds.has(nextDsId)) {
        nextDsId = dsList[0].id;
        setActiveDatasetId(nextDsId);
      }
      const matching = exps.filter((e) => e.dataset?.key === nextDsId);
      if (matching.length > 0) {
        setSelectedExp(matching[0]);
      } else if (exps.length > 0) {
        setSelectedExp(exps[0]);
      } else {
        setSelectedExp(null);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (publisher) {
      loadAll();
    }
  }, [publisher]);

  const inspectDatasetById = async (id = activeDatasetId, leak = inspectLeakage) => {
    if (!id) return;
    setError('');
    try {
      const info = await api.inspectDataset(id, { leakage: leak });
      setDatasetInfo(info);
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    if (publisher && (activePage === 'testing' || activePage === 'results')) {
      inspectDatasetById(activeDatasetId, inspectLeakage);
    }
  }, [publisher, activePage, activeDatasetId, inspectLeakage]);

  const fetchAdaptiveRecommendation = async (dsId = activeDatasetId) => {
    if (!dsId) return;
    setLoadingRec(true);
    try {
      const rec = await api.getAdaptiveRecommendation(dsId);
      setRecommendation(rec);
    } catch {
      setRecommendation(null);
    } finally {
      setLoadingRec(false);
    }
  };

  const fetchKnowledgeGraph = async (dsId = activeDatasetId, showAll = kgScopeAll) => {
    try {
      const g = await api.getKnowledgeGraph(showAll ? null : dsId);
      setKnowledgeGraph(g);
    } catch {
      setKnowledgeGraph(null);
    }
  };

  useEffect(() => {
    if (publisher && activePage === 'testing') {
      fetchAdaptiveRecommendation(activeDatasetId);
    }
  }, [publisher, activePage, activeDatasetId]);

  useEffect(() => {
    if (publisher && activePage === 'results' && resultSubTab === 'provenance') {
      fetchKnowledgeGraph(activeDatasetId, kgScopeAll);
    }
  }, [publisher, activePage, resultSubTab, activeDatasetId, kgScopeAll, currentResultExp?.experiment_id]);

  useEffect(() => {
    setReplayResult(null);
    if (currentResultExp?.proposed_remediation) {
      setInterveneCols(currentResultExp.proposed_remediation.drop_columns || []);
      setInterveneDedupe(Boolean(currentResultExp.proposed_remediation.deduplicate));
    } else {
      setInterveneCols([]);
      setInterveneDedupe(false);
    }
  }, [currentResultExp?.experiment_id, currentResultExp?.status]);

  const [statementCustom, setStatementCustom] = useState(false);

  const selectDataset = (dsId, targetPage = null, targetSubTab = null) => {
    const meta = datasets.find((d) => d.id === dsId);
    const dsTask = meta?.task === 'regression' ? 'regression' : meta?.task === 'time_series' ? 'time_series' : 'classification';
    const dsLabel = meta?.name || dsId;
    setActiveDatasetId(dsId);
    setForm((prev) => {
      const nextBase =
        dsTask === 'classification'
          ? prev.baseline_model === 'ridge'
            ? 'logistic_regression'
            : prev.baseline_model
          : prev.baseline_model === 'logistic_regression'
          ? 'ridge'
          : prev.baseline_model;
      const nextMetric =
        dsTask === 'classification'
          ? ['r2_score', 'neg_rmse', 'neg_mae'].includes(prev.target_metric)
            ? 'accuracy'
            : prev.target_metric
          : ['accuracy', 'balanced_accuracy', 'f1_score', 'roc_auc'].includes(prev.target_metric)
          ? 'r2_score'
          : prev.target_metric;
      return {
        ...prev,
        dataset_name: dsId,
        task_type: dsTask,
        baseline_model: nextBase,
        target_metric: nextMetric,
        statement: statementCustom
          ? prev.statement
          : `${prev.challenger_model} outperforms ${nextBase} on ${dsLabel}.`,
      };
    });

    const matching = recentList.filter((e) => e.dataset?.key === dsId);
    setSelectedExp(matching[0] || null);
    if (targetSubTab) setResultSubTab(targetSubTab);
    if (targetPage) {
      setActivePage(targetPage);
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  };

  const handlePublisherAuth = (session) => {
    try {
      localStorage.setItem(STORAGE_PUB_KEY, JSON.stringify(session));
    } catch {
      // ignore storage quota issue
    }
    setPublisherSession(session);
    setDashboard(null);
    setSelectedExp(null);
    setActivePage('dashboard');
    setPublisher(session);
    setForm((prev) => ({
      ...prev,
      project_id: session.default_project_id || prev.project_id,
    }));
    setNotice(`Signed in with Google as ${session.full_name} (${session.email}).`);
  };

  const handleLogout = () => {
    try {
      localStorage.removeItem(STORAGE_PUB_KEY);
    } catch {
      // ignore
    }
    setPublisherSession(null);
    setPublisher(null);
    setDashboard(null);
    setDatasets([]);
    setSelectedExp(null);
    setActiveDatasetId('diabetes_clinical');
    setDatasetInfo(null);
    setRecommendation(null);
    setKnowledgeGraph(null);
    setReplayResult(null);
    setBenchmarkData(null);
    setNotice('');
    setError('');
  };

  const handleParseNL = async () => {
    setError('');
    try {
      const parsed = await api.parseHypothesis(nlQuery);
      const qLower = nlQuery.toLowerCase();
      const mentionedExplicitDs = ['cancer', 'diabetes', 'wine', 'synthetic', 'progression', 'timeseries', 'time series', 'icu', 'housing', 'clinical'].some((k) =>
        qLower.includes(k)
      );
      const nextDs = mentionedExplicitDs ? parsed.dataset_name : activeDatasetId;
      const meta = datasets.find((d) => d.id === nextDs);
      const nextTask = meta?.task === 'regression' ? 'regression' : meta?.task === 'time_series' ? 'time_series' : (parsed.task_type || 'classification');
      setActiveDatasetId(nextDs);
      setStatementCustom(true);
      setForm((prev) => ({
        ...prev,
        statement: parsed.statement,
        task_type: nextTask,
        baseline_model: parsed.baseline_model,
        challenger_model: parsed.challenger_model,
        dataset_name: nextDs,
        target_metric: nextTask === 'classification' ? parsed.target_metric : 'r2_score',
        expected_margin: parsed.expected_margin,
      }));
      setNotice(`Hypothesis Agent locked claim onto dataset '${nextDs}'.`);
    } catch (err) {
      setError(err.message);
    }
  };

  const executeExperimentPayload = async (payload) => {
    setRunningExp(true);
    setError('');
    setNotice('');
    try {
      const result = await api.runExperiment(payload);
      const dsKey = result.dataset?.key || payload.dataset_name;
      setActiveDatasetId(dsKey);
      setSelectedExp(result);
      await loadAll(dsKey);
      setNotice(
        `Test finished on '${dsKey}' (${result.verdict.verdict} — Reliability: ${result.verdict.evidence_reliability_score}/100). Viewing Part 2 Results.`
      );
      setResultSubTab('verdict');
      setActivePage('results');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (err) {
      setError(err.message);
    } finally {
      setRunningExp(false);
    }
  };

  const handleSubmitExperiment = (e) => {
    e.preventDefault();
    executeExperimentPayload({
      ...form,
      dataset_name: activeDatasetId,
      expected_margin: Number(form.expected_margin) || 0.015,
      noise_level: Number(form.noise_level) || 0.0,
      imbalance_ratio: form.imbalance_ratio ? Number(form.imbalance_ratio) : null,
    });
  };

  const handlePreset = (type) => {
    if (type === 'valid') {
      executeExperimentPayload({
        statement: 'Random Forest achieves superior accuracy over Logistic Regression on Clinical Diabetes Risk data.',
        baseline_model: 'logistic_regression',
        challenger_model: 'random_forest',
        dataset_name: 'diabetes_clinical',
        target_metric: 'accuracy',
        expected_margin: 0.015,
        project_id: form.project_id,
        inject_leakage: false,
        noise_level: 0.0,
        auto_remediate: false,
      });
    } else if (type === 'leakage') {
      executeExperimentPayload({
        statement: 'Gradient Boosting achieves ~99.8% predictive accuracy on clinical patient tracking data.',
        baseline_model: 'logistic_regression',
        challenger_model: 'gradient_boosting',
        dataset_name: 'synthetic',
        target_metric: 'accuracy',
        expected_margin: 0.02,
        project_id: form.project_id,
        inject_leakage: true,
        noise_level: 0.0,
        auto_remediate: true,
      });
    } else if (type === 'noise') {
      executeExperimentPayload({
        statement: 'Decision Tree outperforms Logistic Regression under severe sensor noise.',
        baseline_model: 'logistic_regression',
        challenger_model: 'decision_tree',
        dataset_name: 'synthetic',
        target_metric: 'accuracy',
        expected_margin: 0.015,
        project_id: form.project_id,
        inject_leakage: false,
        noise_level: 0.75,
        auto_remediate: false,
      });
    } else if (type === 'timeseries_leak') {
      executeExperimentPayload({
        statement: 'Random Forest forecasts ICU glucose levels with R2 > 0.95 under temporal monitoring.',
        task_type: 'time_series',
        baseline_model: 'ridge',
        challenger_model: 'random_forest',
        dataset_name: 'clinical_timeseries',
        target_metric: 'r2_score',
        expected_margin: 0.02,
        project_id: form.project_id,
        temporal_leakage: true,
        auto_remediate: true,
      });
    } else if (type === 'tree_search') {
      executeExperimentPayload({
        statement: 'Progressive Agentic Tree-Search discovers an optimal classifier beating Logistic Regression on Breast Cancer.',
        task_type: 'classification',
        baseline_model: 'logistic_regression',
        challenger_model: 'random_forest',
        dataset_name: 'breast_cancer',
        target_metric: 'accuracy',
        expected_margin: 0.01,
        project_id: form.project_id,
        tree_search: true,
      });
    }
  };

  const handleCsvUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError('');
    try {
      const res = await api.uploadCsv(file);
      const dsRes = await api.getDatasets();
      const updatedList = dsRes.datasets || [];
      setDatasets(updatedList);
      setActiveDatasetId(res.dataset_id);
      setForm((prev) => ({ ...prev, dataset_name: res.dataset_id }));
      setDatasetInfo(res.inspection);
      setNotice(
        `Uploaded '${res.filename}' (${res.inspection.rows} rows × ${res.inspection.columns} cols, target: ${res.inspection.metadata?.target_column || 'target'}). Locked into Part 1 Testing.`
      );
      setActivePage('testing');
    } catch (err) {
      setError(err.message);
    }
  };

  const handleCreateProject = async (e) => {
    e.preventDefault();
    if (!newProjName.trim()) return;
    setCreatingProj(true);
    setError('');
    try {
      const created = await api.createProject(newProjName.trim(), 'Publisher verification workspace');
      setNewProjName('');
      setForm((prev) => ({ ...prev, project_id: created.id }));
      await loadAll();
      setNotice(`Created publisher workspace '${created.name}' (${created.id}).`);
    } catch (err) {
      setError(err.message);
    } finally {
      setCreatingProj(false);
    }
  };

  const handleDeleteExp = async (id, e) => {
    e.stopPropagation();
    try {
      await api.deleteExperiment(id);
      if (selectedExp?.experiment_id === id) setSelectedExp(null);
      await loadAll();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleRunBenchmark = async () => {
    setRunningBench(true);
    setError('');
    try {
      const res = await api.runBenchmark(2);
      setBenchmarkData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setRunningBench(false);
    }
  };

  const downloadReport = () => {
    if (!currentResultExp?.report_markdown) return;
    const blob = new Blob([currentResultExp.report_markdown], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${activeDatasetId}_${currentResultExp.hypothesis?.id || 'report'}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadLatex = () => {
    if (!currentResultExp?.report_latex) return;
    const blob = new Blob([currentResultExp.report_latex], { type: 'application/x-tex' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${activeDatasetId}_${currentResultExp.hypothesis?.id || 'manuscript'}.tex`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadHtml = () => {
    if (!currentResultExp?.report_html) return;
    const blob = new Blob([currentResultExp.report_html], { type: 'text/html' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${activeDatasetId}_${currentResultExp.hypothesis?.id || 'dossier'}.html`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const applyRecommendation = () => {
    if (!recommendation) return;
    setStatementCustom(false);
    setForm((prev) => ({
      ...prev,
      baseline_model: recommendation.recommended_baseline || prev.baseline_model,
      challenger_model: recommendation.recommended_challenger || prev.challenger_model,
      target_metric: recommendation.recommended_metric || prev.target_metric,
      bayes_opt: Boolean(recommendation.bayes_opt),
      auto_tune: false,
      tree_search: Boolean(recommendation.tree_search),
      auto_remediate: Boolean(recommendation.auto_remediate),
      statement: `${recommendation.recommended_challenger} outperforms ${recommendation.recommended_baseline} on ${activeDatasetMeta?.name || activeDatasetId} (${recommendation.recommended_metric}).`,
    }));
    setNotice(
      `Applied Adaptive Recommender: ${recommendation.recommended_challenger} vs ${recommendation.recommended_baseline} optimizing ${recommendation.recommended_metric}.`
    );
  };

  const handleReplayExperiment = async () => {
    if (!currentResultExp?.experiment_id) return;
    setReplaying(true);
    setError('');
    try {
      const rep = await api.replayExperiment(currentResultExp.experiment_id);
      setReplayResult(rep);
      setNotice(
        `Replay complete (${rep.status}): Delta diff=${rep.delta_diff}, Root match=${rep.exact_root_match ? 'YES' : 'NO'}.`
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setReplaying(false);
    }
  };

  const handleHumanDecision = async (decision) => {
    if (!currentResultExp?.experiment_id) return;
    setSubmittingHuman(true);
    setError('');
    try {
      const updated = await api.submitDecision(currentResultExp.experiment_id, {
        decision,
        rationale: humanRationale,
        reviewer_name: publisher.full_name,
        reviewer_email: publisher.email,
      });
      setSelectedExp(updated);
      setHumanRationale('');
      await loadAll(activeDatasetId);
      fetchKnowledgeGraph(activeDatasetId, kgScopeAll);
      setNotice(`Recorded signed Publisher Decision '${decision}' and sealed into SHA-256 ledger.`);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmittingHuman(false);
    }
  };

  const handleIntervene = async (action) => {
    if (!currentResultExp?.experiment_id) return;
    setSubmittingHuman(true);
    setError('');
    try {
      const updated = await api.interveneExperiment(currentResultExp.experiment_id, {
        action,
        drop_columns: interveneCols,
        deduplicate: interveneDedupe,
        class_weight: currentResultExp.proposed_remediation?.class_weight || null,
        reviewer_name: publisher.full_name,
        reviewer_email: publisher.email,
        rationale: humanRationale,
      });
      setSelectedExp(updated);
      setHumanRationale('');
      await loadAll(activeDatasetId);
      fetchKnowledgeGraph(activeDatasetId, kgScopeAll);
      setNotice(
        action === 'APPROVE'
          ? `Approved Human Intervention: Iteration 2 completed (${updated.verdict?.verdict}).`
          : 'Human Researcher kept Iteration-1 results without remediation.'
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmittingHuman(false);
    }
  };

  // Show Publisher Login Portal first if unauthenticated
  if (!publisher) {
    return <PublisherLogin onAuthenticated={handlePublisherAuth} />;
  }

  const navItems = [
    { id: 'dashboard', label: '1. Overview' },
    { id: 'testing', label: '2. Testing (Part 1)' },
    { id: 'results', label: '3. Results (Part 2)' },
    { id: 'benchmark', label: 'Benchmarks' },
  ];

  const seedTest = currentResultExp?.adversarial_tests?.find((t) => t.test_name.includes('Seed'));
  const noiseTest = currentResultExp?.adversarial_tests?.find((t) => t.test_name.includes('Noise'));
  const counterTest = currentResultExp?.adversarial_tests?.find((t) => t.test_name.includes('Counterexample'));
  const sliceTest = currentResultExp?.adversarial_tests?.find((t) => t.test_name.includes('Subgroup'));
  const driftTest = currentResultExp?.adversarial_tests?.find((t) => t.test_name.includes('Covariate Drift'));
  const shortcutTest = currentResultExp?.adversarial_tests?.find((t) => t.test_name.includes('Shortcut'));
  const activeMetrics = form.task_type === 'classification' ? CLASSIFICATION_METRICS : REGRESSION_METRICS;
  const chalModelRes = currentResultExp?.model_results?.find((m) => m.role === 'challenger');
  const isRegExp = ['regression', 'time_series'].includes(currentResultExp?.hypothesis?.task_type);

  const reliabilitySeries = recentList
    .slice(0, 8)
    .reverse()
    .map((e) => Number(e.verdict?.evidence_reliability_score ?? 50));
  const riskSeries = recentList
    .slice(0, 8)
    .reverse()
    .map((e) => 100 - Number(e.verdict?.evidence_reliability_score ?? 50));
  const flaggedAlerts = recentList.filter((e) => e.verdict?.verdict !== 'SUPPORTED').slice(0, 2);
  const heroAlerts = flaggedAlerts.length > 0 ? flaggedAlerts : recentList.slice(0, 2);

  // Reusable Dataset Context Selector across Part 1 (Testing) and Part 2 (Results)
  const renderDatasetContextBar = () => (
    <div className="dataset-context-bar">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
        <div>
          <span style={{ fontSize: 11, fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--text-muted)' }}>
            Select Dataset Workspace (Currently Locked To):
          </span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 3, flexWrap: 'wrap' }}>
            <Database size={16} color="#2563eb" />
            <strong style={{ fontSize: 16 }}>{activeDatasetMeta?.name || activeDatasetId}</strong>
            <span className="badge badge-info">{activeDatasetId}</span>
            <span className="tool-pill tool-pill-mint">{datasetExperiments.length} Recorded Run(s)</span>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <label className="btn" style={{ cursor: 'pointer', marginBottom: 0 }}>
            <Upload size={14} /> Upload CSV Dataset
            <input type="file" accept=".csv" onChange={handleCsvUpload} style={{ display: 'none' }} />
          </label>
          <button
            className={`btn ${activePage === 'testing' ? 'btn-primary' : ''}`}
            onClick={() => setActivePage('testing')}
          >
            Part 1: Inspect &amp; Test
          </button>
          <button
            className={`btn ${activePage === 'results' ? 'btn-primary' : ''}`}
            onClick={() => setActivePage('results')}
          >
            Part 2: View Results ({datasetExperiments.length})
          </button>
        </div>
      </div>

      <div className="dataset-pill-strip">
        {datasets.map((ds) => {
          const count = recentList.filter((e) => e.dataset?.key === ds.id).length;
          const isActive = ds.id === activeDatasetId;
          return (
            <button
              key={ds.id}
              type="button"
              className={`ds-pill ${isActive ? 'active' : ''}`}
              onClick={() => selectDataset(ds.id)}
            >
              <span>{ds.name}</span>
              <span className="ds-pill-count">{count}</span>
            </button>
          );
        })}
      </div>
    </div>
  );

  return (
    <div className="app-page">
      {/* Sticky Dribbble Top Bar */}
      <header className="topbar-wrap">
        <div className="topbar">
          <div className="topbar-left">
            <button
              className="brand-mark"
              onClick={() => setActivePage('dashboard')}
              title="PROOFLOOP AI Home"
            >
              PL
            </button>
            <div className="workspace-pill">
              <Layers size={14} color="#5c606a" />
              <select
                className="workspace-select"
                value={form.project_id}
                onChange={(e) => setForm((prev) => ({ ...prev, project_id: e.target.value }))}
                aria-label="Publisher Workspace"
              >
                {(dashboard?.projects?.length
                  ? dashboard.projects
                  : [{ id: form.project_id, name: `${publisher.organization} Desk` }]
                ).map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <nav className="topbar-nav" aria-label="Workflow Steps">
            {navItems.map((item) => (
              <button
                key={item.id}
                className={`topbar-tab ${activePage === item.id ? 'active' : ''}`}
                onClick={() => setActivePage(item.id)}
              >
                {item.label}
              </button>
            ))}
          </nav>

          <div className="topbar-right">
            <button
              className="icon-btn"
              onClick={() => loadAll(activeDatasetId)}
              disabled={loading}
              title="Refresh data"
            >
              <RefreshCw size={15} />
            </button>
            <button
              className="icon-btn"
              onClick={() => {
                setResultSubTab('audits');
                setActivePage('results');
              }}
              title="Inspect caught flaws"
            >
              <Bell size={15} />
              {(dashboard?.summary?.falsified_count ?? 0) > 0 && <span className="icon-dot" />}
            </button>
            <div
              className="avatar-chip"
              title={`${publisher.full_name} (${publisher.email})`}
            >
              {publisher.avatar_url ? (
                <img
                  src={publisher.avatar_url}
                  alt=""
                  style={{ width: 18, height: 18, borderRadius: '50%', objectFit: 'cover', marginRight: 4 }}
                />
              ) : (
                <span className="dot" style={{ background: 'var(--emerald-bright)', marginRight: 2 }} />
              )}
              {publisher.full_name.split(' ')[0]} ({publisher.email})
            </div>
            <button
              className="icon-btn"
              onClick={handleLogout}
              title="Sign Out Publisher"
            >
              <LogOut size={15} />
            </button>
          </div>
        </div>
      </header>

      <main className="main-container">
        {error && (
          <div className="alert-box alert-error">
            <strong>Error:</strong> {error}
          </div>
        )}
        {notice && (
          <div className="alert-box alert-success">
            <strong>PROOFLOOP:</strong> {notice}
          </div>
        )}

        {/* PAGE 1: PUBLISHER OVERVIEW & PER-DATASET DIRECTORY */}
        {activePage === 'dashboard' && (
          <div>
            <section className="hero-banner">
              <div>
                <div className="hero-eyebrow">
                  Signed in as <strong>{publisher.full_name}</strong> · {publisher.organization}
                </div>
                <h1 className="hero-title">Pick a dataset, test it cleanly, verify every claim</h1>
                {showTooltips && (
                  <p className="hero-sub">
                    Every test and verdict in PROOFLOOP is grouped by dataset so you never confuse
                    which results belong to which dataset. Open <strong>Part 1</strong> to test any
                    dataset and view its certified proof in <strong>Part 2</strong>.
                  </p>
                )}
                <div className="hero-cta-row">
                  <button
                    className="btn btn-primary btn-pill"
                    onClick={() => setActivePage('testing')}
                  >
                    <FlaskConical size={15} /> Go to Testing (Part 1)
                  </button>
                  <button
                    className="btn btn-pill"
                    onClick={() => setActivePage('results')}
                  >
                    <ShieldCheck size={15} /> View Dataset Results (Part 2)
                  </button>
                </div>
              </div>

              <div className="hero-visual-panel">
                <div className="floating-alerts-card">
                  {heroAlerts.length === 0 ? (
                    <div className="floating-alert-row" style={{ borderBottom: 'none' }}>
                      <div className="floating-alert-head">
                        <span>No Dataset Verifications Yet</span>
                        <span className="floating-alert-meta">Ready</span>
                      </div>
                      <button
                        className="alert-pill-banner alert-pill-banner-green"
                        onClick={() => handlePreset('valid')}
                      >
                        <span>Run First Clinical Test</span>
                        <ChevronRight size={14} />
                      </button>
                    </div>
                  ) : (
                    heroAlerts.map((exp) => {
                      const isBad = exp.verdict?.verdict !== 'SUPPORTED';
                      return (
                        <div key={exp.experiment_id} className="floating-alert-row">
                          <div className="floating-alert-head">
                            <span>Dataset: {exp.dataset?.key} · {exp.hypothesis?.id}</span>
                            <span className="floating-alert-meta">
                              {exp.verdict?.evidence_reliability_score}/100
                            </span>
                          </div>
                          <button
                            className={`alert-pill-banner ${isBad ? 'alert-pill-banner-red' : 'alert-pill-banner-green'}`}
                            onClick={() => {
                              setActiveDatasetId(exp.dataset?.key || activeDatasetId);
                              setSelectedExp(exp);
                              setResultSubTab('verdict');
                              setActivePage('results');
                            }}
                          >
                            <span>
                              {isBad
                                ? `Inspect ${exp.dataset?.key} Flaw (${exp.verdict?.verdict})`
                                : `Open ${exp.dataset?.key} Proof (Part 2)`}
                            </span>
                            <ChevronRight size={14} />
                          </button>
                        </div>
                      );
                    })
                  )}
                  <div className="floating-alerts-footer">
                    <button className="link-quiet" onClick={() => setActivePage('results')}>
                      Open Dataset Results Workspace &gt;
                    </button>
                  </div>
                </div>
              </div>
            </section>

            {/* Dataset-by-Dataset Directory Cards */}
            <div className="section-bar">
              <div>
                <h2 className="section-title">Datasets in Your Lab ({datasets.length})</h2>
                {showTooltips && (
                  <div className="section-sub">
                    Choose a dataset card to either test claims against it (Part 1) or inspect its results (Part 2)
                  </div>
                )}
              </div>
              <label className="btn" style={{ cursor: 'pointer', marginBottom: 0 }}>
                <Upload size={14} /> Upload Custom CSV
                <input type="file" accept=".csv" onChange={handleCsvUpload} style={{ display: 'none' }} />
              </label>
            </div>

            <div className="dataset-card-grid">
              {datasets.map((ds) => {
                const dsRuns = recentList.filter((e) => e.dataset?.key === ds.id);
                const latest = dsRuns[0];
                return (
                  <div key={ds.id} className="dataset-directory-card">
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                        <span className="badge badge-info">{ds.task}</span>
                        {latest ? (
                          <VerdictBadge verdict={latest.verdict?.verdict} />
                        ) : (
                          <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>No tests yet</span>
                        )}
                      </div>
                      <div style={{ fontWeight: 700, fontSize: 15, marginBottom: 4 }}>{ds.name}</div>
                      <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                        {ds.samples} rows × {ds.features} cols · {dsRuns.length} run(s)
                      </div>
                    </div>

                    <div style={{ display: 'flex', gap: 8, marginTop: 4 }}>
                      <button
                        className="btn btn-primary"
                        style={{ flex: 1, justifyContent: 'center', padding: '7px 10px', fontSize: 12 }}
                        onClick={() => selectDataset(ds.id, 'testing')}
                      >
                        Part 1: Test
                      </button>
                      <button
                        className="btn"
                        style={{ flex: 1, justifyContent: 'center', padding: '7px 10px', fontSize: 12 }}
                        onClick={() => selectDataset(ds.id, 'results', 'verdict')}
                      >
                        Part 2: Results ({dsRuns.length})
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Draft 2 Pastel Suites */}
            <div className="section-bar">
              <div>
                <h2 className="section-title">One-Click Signature Verification Scenarios</h2>
                {showTooltips && (
                  <div className="section-sub">
                    Automatically runs Part 1 testing on the matching dataset and opens its Part 2 proof
                  </div>
                )}
              </div>
              <div className="tools-cluster">
                <span className="tools-label">Connected Tools:</span>
                <span className="tool-pill tool-pill-mint">ASVL 18-Vector + Causal</span>
                <span className="tool-pill tool-pill-neutral">3-Judge Tribunal</span>
                <span className="tool-pill tool-pill-neutral">Conformal UQ + KG</span>
              </div>
            </div>

            <div className="pastel-grid-4">
              <button className="pastel-tile pastel-tile-sky" disabled={runningExp} onClick={() => handlePreset('valid')}>
                <div>
                  <div className="pastel-tile-title">Diabetes Clinical Baseline</div>
                  <div className="pastel-tile-desc">Dataset: diabetes_clinical · RF vs LR clean baseline</div>
                </div>
                <span className="tile-pill-btn">
                  {runningExp ? 'Running...' : 'Run Test'} <ChevronRight size={13} />
                </span>
              </button>

              <button className="pastel-tile pastel-tile-lavender" disabled={runningExp} onClick={() => handlePreset('leakage')}>
                <div>
                  <div className="pastel-tile-title">Synthetic Leakage + Auto-Fix</div>
                  <div className="pastel-tile-desc">Dataset: synthetic · Catches proxy leak &amp; fixes Iter 2</div>
                </div>
                <span className="tile-pill-btn">
                  {runningExp ? 'Running...' : 'Run Trap'} <ChevronRight size={13} />
                </span>
              </button>

              <button className="pastel-tile pastel-tile-rose" disabled={runningExp} onClick={() => handlePreset('timeseries_leak')}>
                <div>
                  <div className="pastel-tile-title">ICU Time-Series Lookahead</div>
                  <div className="pastel-tile-desc">Dataset: clinical_timeseries · Temporal leak check</div>
                </div>
                <span className="tile-pill-btn">
                  {runningExp ? 'Running...' : 'Run Temporal'} <ChevronRight size={13} />
                </span>
              </button>

              <button className="pastel-tile pastel-tile-mint" disabled={runningExp} onClick={() => handlePreset('tree_search')}>
                <div>
                  <div className="pastel-tile-title">Breast Cancer Tree-Search</div>
                  <div className="pastel-tile-desc">Dataset: breast_cancer · Sakana pruning search</div>
                </div>
                <span className="tile-pill-btn">
                  {runningExp ? 'Running...' : 'Run Search'} <ChevronRight size={13} />
                </span>
              </button>
            </div>

            {/* Telemetry Split Card */}
            <div className="card" style={{ marginBottom: 22 }}>
              <div className="card-header-flex">
                <div className="card-title">Publisher Telemetry Across All Datasets</div>
                <form onSubmit={handleCreateProject} style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <input
                    className="input"
                    style={{ width: 230, padding: '6px 10px' }}
                    value={newProjName}
                    onChange={(e) => setNewProjName(e.target.value)}
                    placeholder="New review workspace..."
                  />
                  <button type="submit" className="btn" disabled={creatingProj}>
                    {creatingProj ? 'Creating...' : '+ Add Workspace'}
                  </button>
                </form>
              </div>

              <div className="telemetry-split">
                <div className="telemetry-half">
                  <div>
                    <div className="kpi-label">Avg Reliability Index</div>
                    <div className="kpi-value">
                      {dashboard?.summary?.avg_reliability_score ?? 0}
                      <span style={{ fontSize: 15, fontWeight: 500, color: 'var(--text-muted)' }}> / 100</span>
                    </div>
                    <div className="delta-chip delta-chip-up">
                      <TrendingUp size={14} />
                      {dashboard?.summary?.supported_count ?? 0} of {dashboard?.summary?.total_experiments ?? 0} claims verified supported
                    </div>
                  </div>
                  <SparklineAreaChart values={reliabilitySeries} tone="green" />
                </div>

                <div className="telemetry-half">
                  <div>
                    <div className="kpi-label">Adversarial Flaw Catch Rate</div>
                    <div className="kpi-value">
                      {dashboard?.summary?.falsified_count ?? 0}
                      <span style={{ fontSize: 15, fontWeight: 500, color: 'var(--text-muted)' }}> caught</span>
                    </div>
                    <div className="delta-chip delta-chip-down">
                      <ShieldAlert size={14} />
                      {dashboard?.summary?.falsification_rate ?? 0}% false-claim interception rate
                    </div>
                  </div>
                  <SparklineAreaChart values={riskSeries} tone="red" />
                </div>
              </div>
            </div>
          </div>
        )}

        {/* PAGE 2: DATASET TESTING (PART 1 OF DATASET FEATURE) */}
        {activePage === 'testing' && (
          <div>
            {renderDatasetContextBar()}

            <div className="part-banner part-banner-testing">
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                <span className="part-badge">Part 1 · Testing</span>
                <div>
                  <div style={{ fontWeight: 700, fontSize: 15 }}>
                    Inspecting &amp; Testing Dataset: {activeDatasetMeta?.name || activeDatasetId}
                  </div>
                  <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
                    Step A shows the exact rows and target column of this dataset; Step B tests your hypothesis against it.
                  </div>
                </div>
              </div>
              <button className="btn" onClick={() => setActivePage('results')}>
                Jump to Part 2 Results ({datasetExperiments.length}) <ArrowRight size={14} />
              </button>
            </div>

            {/* Part 1A: Dataset Schema & Inspection */}
            <div className="card" style={{ marginBottom: 20 }}>
              <div className="card-header-flex">
                <div className="card-title">
                  <Database size={17} color="#2563eb" /> Part 1A. Data Snapshot &amp; Leakage Scan — {activeDatasetMeta?.name || activeDatasetId}
                </div>
                <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
                  <label className="toggle-row" style={{ padding: '6px 10px' }}>
                    <input
                      type="checkbox"
                      checked={inspectLeakage}
                      onChange={(e) => setInspectLeakage(e.target.checked)}
                    />
                    <span style={{ fontSize: 12.5, fontWeight: 600 }}>Preview Leakage Injection</span>
                  </label>
                </div>
              </div>

              {datasetInfo && (
                <>
                  <div className="kpi-grid" style={{ marginBottom: 16 }}>
                    <div className="card" style={{ background: 'var(--bg-subtle)' }}>
                      <div className="kpi-label">Rows</div>
                      <div className="kpi-value">{datasetInfo.rows}</div>
                    </div>
                    <div className="card" style={{ background: 'var(--bg-subtle)' }}>
                      <div className="kpi-label">Model Features</div>
                      <div className="kpi-value">{datasetInfo.columns}</div>
                    </div>
                    <div className="card" style={{ background: 'var(--bg-subtle)' }}>
                      <div className="kpi-label">Detected Target</div>
                      <div className="kpi-value" style={{ fontSize: 20 }}>
                        {datasetInfo.metadata?.target_column || 'target'}
                      </div>
                    </div>
                    <div className="card" style={{ background: 'var(--bg-subtle)' }}>
                      <div className="kpi-label">Distribution / Duplicates</div>
                      <div className="mono" style={{ fontSize: 12, marginTop: 8 }}>
                        Dupes: {datasetInfo.duplicate_rows} ·{' '}
                        {Object.entries(datasetInfo.class_distribution || {})
                          .map(([k, v]) => `${k}:${v}`)
                          .join(' | ')}
                      </div>
                    </div>
                  </div>

                  <div className="grid-2" style={{ marginBottom: 0 }}>
                    <div className="table-wrap">
                      <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 8 }}>
                        Top Feature Correlations ({activeDatasetId})
                      </div>
                      <table>
                        <thead>
                          <tr>
                            <th>Feature</th>
                            <th>Corr (r)</th>
                            <th>Flag</th>
                          </tr>
                        </thead>
                        <tbody>
                          {datasetInfo.feature_stats.slice(0, 6).map((f) => (
                            <tr key={f.name}>
                              <td className="mono">{f.name}</td>
                              <td className="mono" style={{ color: f.suspicious_leakage ? 'var(--crimson)' : 'var(--text-primary)', fontWeight: 700 }}>
                                {f.target_correlation}
                              </td>
                              <td>
                                {f.suspicious_leakage ? (
                                  <span className="badge badge-falsified">LEAK RISK</span>
                                ) : (
                                  <span className="badge badge-supported">CLEAN</span>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    <div className="table-wrap">
                      <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 8 }}>
                        Sample Rows ({activeDatasetId})
                      </div>
                      {datasetInfo.preview_rows?.length > 0 && (
                        <table>
                          <thead>
                            <tr>
                              {Object.keys(datasetInfo.preview_rows[0]).slice(0, 5).map((col) => (
                                <th key={col}>{col}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {datasetInfo.preview_rows.slice(0, 5).map((row, idx) => (
                              <tr key={idx}>
                                {Object.keys(datasetInfo.preview_rows[0]).slice(0, 5).map((col) => (
                                  <td key={col} className="mono" style={{ fontSize: 12 }}>{String(row[col])}</td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      )}
                    </div>
                  </div>
                </>
              )}
            </div>

            {/* Part 1B: Hypothesis Parser & Run Form */}
            <div className="card" style={{ marginBottom: 18 }}>
              <div className="card-title">
                <Sparkles size={17} color="#df6b3b" /> Quick Helper: Parse Natural-Language Claim (Optional)
              </div>
              <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
                <input
                  className="input"
                  style={{ flex: 1, minWidth: 260 }}
                  value={nlQuery}
                  onChange={(e) => setNlQuery(e.target.value)}
                  placeholder="e.g., Random Forest outperforms Logistic Regression on spam prediction"
                />
                <button type="button" className="btn" onClick={handleParseNL}>
                  Parse Claim
                </button>
              </div>
            </div>

            {/* Part 1A+: Adaptive Experiment Intelligence & Research Memory */}
            {recommendation && (
              <div className="adaptive-banner">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
                      <span className="part-badge" style={{ background: '#6f49d8' }}>Adaptive Experiment Intelligence</span>
                      <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                        Memory Runs: {recommendation.history_count} · Confidence: {(recommendation.confidence * 100).toFixed(0)}% · Linear Sep: {((recommendation.dataset_profile?.linear_separability ?? 0.5) * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div style={{ fontWeight: 700, fontSize: 14, color: 'var(--text-primary)' }}>
                      Next Recommended Test: <span className="mono">{recommendation.recommended_challenger}</span> vs{' '}
                      <span className="mono">{recommendation.recommended_baseline}</span> ({recommendation.recommended_metric}
                      {recommendation.bayes_opt ? ' + Bayes GP-EI' : recommendation.tree_search ? ' + Tree-Search' : ''})
                    </div>
                    <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 4 }}>
                      {recommendation.rationale}
                    </div>
                  </div>
                  <button type="button" className="btn btn-primary btn-pill" onClick={applyRecommendation} disabled={loadingRec}>
                    <Sparkles size={14} /> Apply Recommended Setup
                  </button>
                </div>
              </div>
            )}

            <form className="card" onSubmit={handleSubmitExperiment}>
              <div className="card-header-flex">
                <div className="card-title">
                  <FlaskConical size={17} color="#2563eb" /> Part 1B. Configure &amp; Run Hypothesis Test on: {activeDatasetMeta?.name || activeDatasetId}
                </div>
                <span className="badge badge-info">Locked Dataset: {activeDatasetId}</span>
              </div>

              <div className="field">
                <label>Research Claim for "{activeDatasetMeta?.name || activeDatasetId}"</label>
                <textarea
                  className="textarea"
                  rows={2}
                  value={form.statement}
                  onChange={(e) => {
                    setStatementCustom(true);
                    setForm({ ...form, statement: e.target.value });
                  }}
                  required
                />
              </div>

              <div className="form-grid">
                <div className="field">
                  <label>Baseline Model (Control)</label>
                  <select
                    className="select"
                    value={form.baseline_model}
                    onChange={(e) => setForm({ ...form, baseline_model: e.target.value })}
                  >
                    {MODELS.map((m) => (
                      <option key={m.id} value={m.id}>{m.label}</option>
                    ))}
                  </select>
                </div>

                <div className="field">
                  <label>Challenger Model (New Proposal)</label>
                  <select
                    className="select"
                    value={form.challenger_model}
                    onChange={(e) => setForm({ ...form, challenger_model: e.target.value })}
                  >
                    {MODELS.map((m) => (
                      <option key={m.id} value={m.id}>{m.label}</option>
                    ))}
                  </select>
                </div>

                <div className="field">
                  <label>Task Paradigm</label>
                  <select
                    className="select"
                    value={form.task_type}
                    onChange={(e) => {
                      const nextTask = e.target.value;
                      setForm({
                        ...form,
                        task_type: nextTask,
                        target_metric: nextTask === 'classification' ? 'accuracy' : 'r2_score',
                      });
                    }}
                  >
                    <option value="classification">Classification</option>
                    <option value="regression">Continuous Regression</option>
                    <option value="time_series">Time-Series Forecasting</option>
                  </select>
                </div>

                <div className="field">
                  <label>Target Metric</label>
                  <select
                    className="select"
                    value={form.target_metric}
                    onChange={(e) => setForm({ ...form, target_metric: e.target.value })}
                  >
                    {activeMetrics.map((m) => (
                      <option key={m.id} value={m.id}>{m.label}</option>
                    ))}
                  </select>
                </div>

                <div className="field">
                  <label>Min Advantage Margin (Δ)</label>
                  <input
                    type="number"
                    step="0.005"
                    className="input"
                    value={form.expected_margin}
                    onChange={(e) => setForm({ ...form, expected_margin: e.target.value })}
                  />
                </div>

                <div className="field">
                  <label>Gaussian Noise Stress (σ)</label>
                  <input
                    type="number"
                    step="0.05"
                    min="0"
                    max="1.5"
                    className="input"
                    value={form.noise_level}
                    onChange={(e) => setForm({ ...form, noise_level: e.target.value })}
                  />
                </div>
              </div>

              <div className="form-grid" style={{ marginTop: 6, marginBottom: 20 }}>
                <label className="toggle-row">
                  <input
                    type="checkbox"
                    checked={form.inject_leakage}
                    onChange={(e) => setForm({ ...form, inject_leakage: e.target.checked })}
                  />
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 13 }}>Inject Target Data Leakage</div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>Tests if ASVL catches proxy leakage</div>
                  </div>
                </label>

                <label className="toggle-row">
                  <input
                    type="checkbox"
                    checked={form.auto_remediate}
                    onChange={(e) => setForm({ ...form, auto_remediate: e.target.checked })}
                  />
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 13 }}>Auto-Remediation Feedback Loop</div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>Strips leaked/duplicate flaws in Iter 2</div>
                  </div>
                </label>

                <label className="toggle-row">
                  <input
                    type="checkbox"
                    checked={form.bayes_opt}
                    onChange={(e) => setForm({ ...form, bayes_opt: e.target.checked, auto_tune: false })}
                  />
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 13 }}>Bayesian GP-EI Optimization</div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>Matern-5/2 GP hyperparameter search</div>
                  </div>
                </label>

                <label className="toggle-row">
                  <input
                    type="checkbox"
                    checked={form.auto_tune}
                    onChange={(e) => setForm({ ...form, auto_tune: e.target.checked, bayes_opt: false })}
                  />
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 13 }}>Controlled CV Grid Tuning</div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>3-fold CV candidate search before ASVL</div>
                  </div>
                </label>

                <label className="toggle-row">
                  <input
                    type="checkbox"
                    checked={form.tree_search}
                    onChange={(e) => setForm({ ...form, tree_search: e.target.checked })}
                  />
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 13 }}>Progressive Agentic Tree-Search</div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>Multi-model branching &amp; pruning search</div>
                  </div>
                </label>

                <label className="toggle-row">
                  <input
                    type="checkbox"
                    checked={form.group_leakage}
                    onChange={(e) => setForm({ ...form, group_leakage: e.target.checked })}
                  />
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 13 }}>Inject Group / Patient Bleed</div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>Simulates cluster correlation across splits</div>
                  </div>
                </label>

                <label className="toggle-row">
                  <input
                    type="checkbox"
                    checked={form.review_before_remediate}
                    onChange={(e) => setForm({ ...form, review_before_remediate: e.target.checked, auto_remediate: e.target.checked ? true : form.auto_remediate })}
                  />
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 13 }}>Human Control Pause (Iter 2)</div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>Wait for Publisher approval before dropping leaked columns</div>
                  </div>
                </label>
              </div>

              <button
                type="submit"
                className="btn btn-primary btn-pill"
                disabled={runningExp}
              >
                <Play size={15} />
                {runningExp
                  ? `Running Verification on ${activeDatasetId}...`
                  : `Run Verification Test on "${activeDatasetMeta?.name || activeDatasetId}"`}
              </button>
            </form>
          </div>
        )}

        {/* PAGE 3: DATASET RESULTS & PROOF (SECOND PART OF DATASET FEATURE) */}
        {activePage === 'results' && (
          <div>
            {renderDatasetContextBar()}

            <div className="part-banner part-banner-results">
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                <span className="part-badge" style={{ background: '#1f7a5c' }}>Part 2 · Dataset Results</span>
                <div>
                  <div style={{ fontWeight: 700, fontSize: 15 }}>
                    Showing Verified Results Strictly For: {activeDatasetMeta?.name || activeDatasetId}
                  </div>
                  <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
                    Every verdict, chart, statistical test, hash block, and report below belongs exclusively to <strong>{activeDatasetId}</strong>.
                  </div>
                </div>
              </div>
              {currentResultExp && <VerdictBadge verdict={currentResultExp.verdict?.verdict} />}
            </div>

            {currentResultExp?.status === 'AWAITING_REVIEW' && currentResultExp?.proposed_remediation && (
              <div className="human-control-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap', marginBottom: 8 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <PauseCircle size={18} color="#c2410c" />
                    <strong style={{ fontSize: 15, color: '#9a3412' }}>
                      Human Researcher Control · Mid-Loop Intervention Paused Before Iteration 2
                    </strong>
                  </div>
                  <span className="badge badge-inconclusive">AWAITING PUBLISHER APPROVAL</span>
                </div>
                <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 10 }}>
                  Iteration 1 detected remediable integrity flaws ({(currentResultExp.proposed_remediation.actions || []).join('; ')}). Review and approve or modify the protocol repair before re-running.
                </p>
                {(currentResultExp.proposed_remediation.drop_columns || []).length > 0 && (
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 10, alignItems: 'center' }}>
                    <span style={{ fontSize: 12, fontWeight: 600 }}>Columns to strip:</span>
                    {currentResultExp.proposed_remediation.drop_columns.map((col) => {
                      const active = interveneCols.includes(col);
                      return (
                        <button
                          key={col}
                          type="button"
                          className={`ds-pill ${active ? 'active' : ''}`}
                          onClick={() =>
                            setInterveneCols((prev) =>
                              prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
                            )
                          }
                        >
                          <span className="mono">{col}</span>
                        </button>
                      );
                    })}
                  </div>
                )}
                <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                  <input
                    className="input"
                    style={{ flex: 1, minWidth: 240 }}
                    value={humanRationale}
                    onChange={(e) => setHumanRationale(e.target.value)}
                    placeholder="Editorial intervention rationale (optional)..."
                  />
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={submittingHuman}
                    onClick={() => handleIntervene('APPROVE')}
                  >
                    <CheckCircle2 size={14} /> {submittingHuman ? 'Running Iter 2...' : 'Approve & Run Iteration 2'}
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={submittingHuman}
                    onClick={() => handleIntervene('SKIP')}
                  >
                    Reject Repair &amp; Finalize Iter 1
                  </button>
                </div>
              </div>
            )}

            {datasetExperiments.length === 0 ? (
              <div className="card empty-chart">
                <div style={{ fontWeight: 700, fontSize: 15, color: 'var(--text-primary)', marginBottom: 6 }}>
                  No test runs recorded yet for "{activeDatasetMeta?.name || activeDatasetId}"
                </div>
                <p style={{ marginBottom: 16 }}>
                  Switch to Part 1 to run your first verification test on this dataset, or click another dataset pill above that already has recorded runs.
                </p>
                <button className="btn btn-primary btn-pill" onClick={() => setActivePage('testing')}>
                  <FlaskConical size={15} /> Go to Part 1: Test "{activeDatasetMeta?.name || activeDatasetId}"
                </button>
              </div>
            ) : (
              <>
                {/* Per-Dataset Run Selector Strip */}
                <div className="card" style={{ marginBottom: 16, padding: '12px 18px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
                    <div style={{ fontSize: 13, fontWeight: 600 }}>
                      Saved Test Runs for <span className="mono">{activeDatasetId}</span> ({datasetExperiments.length}):
                    </div>
                    <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                      {datasetExperiments.map((exp, idx) => {
                        const isSel = exp.experiment_id === currentResultExp?.experiment_id;
                        return (
                          <button
                            key={exp.experiment_id}
                            className={`ds-pill ${isSel ? 'active' : ''}`}
                            onClick={() => setSelectedExp(exp)}
                          >
                            <span>#{idx + 1} · {exp.hypothesis?.challenger_model} vs {exp.hypothesis?.baseline_model}</span>
                            <span>({exp.verdict?.evidence_reliability_score}/100)</span>
                          </button>
                        );
                      })}
                      <button
                        className="btn"
                        style={{ padding: '5px 8px' }}
                        title="Delete this run"
                        onClick={(e) => handleDeleteExp(currentResultExp.experiment_id, e)}
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  </div>
                </div>

                {/* Part 2 Sub-Navigation */}
                <div className="subtabs-bar">
                  <button
                    className={`subtab-btn ${resultSubTab === 'verdict' ? 'active' : ''}`}
                    onClick={() => setResultSubTab('verdict')}
                  >
                    Verdict &amp; Model Comparison
                  </button>
                  <button
                    className={`subtab-btn ${resultSubTab === 'audits' ? 'active' : ''}`}
                    onClick={() => setResultSubTab('audits')}
                  >
                    18-Vector &amp; Causal Audits ({currentResultExp.adversarial_tests.length})
                  </button>
                  <button
                    className={`subtab-btn ${resultSubTab === 'stats' ? 'active' : ''}`}
                    onClick={() => setResultSubTab('stats')}
                  >
                    Statistics, Conformal UQ &amp; E-Values
                  </button>
                  <button
                    className={`subtab-btn ${resultSubTab === 'provenance' ? 'active' : ''}`}
                    onClick={() => setResultSubTab('provenance')}
                  >
                    Provenance, Graph &amp; Replay
                  </button>
                  <button
                    className={`subtab-btn ${resultSubTab === 'reports' ? 'active' : ''}`}
                    onClick={() => setResultSubTab('reports')}
                  >
                    Export Reports
                  </button>
                </div>

                {/* SUB-TAB 1: VERDICT & MODEL METRICS */}
                {resultSubTab === 'verdict' && (
                  <>
                    <div className="alert-box alert-info">
                      <strong>Dataset: {activeDatasetId} · Claim ({currentResultExp.hypothesis?.id}):</strong> {currentResultExp.hypothesis?.statement}
                    </div>

                    <div className="grid-2">
                      <div className="card" style={{ display: 'flex', gap: 22, alignItems: 'center' }}>
                        <ReliabilityGauge
                          score={currentResultExp.verdict?.evidence_reliability_score || 0}
                          verdict={currentResultExp.verdict?.verdict}
                        />
                        <div>
                          <div className="kpi-label">Verdict on {activeDatasetId}</div>
                          <div style={{ margin: '8px 0', display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                            <VerdictBadge verdict={currentResultExp.verdict?.verdict} />
                            {currentResultExp.verdict?.stop_reason && (
                              <span className="badge badge-info mono" style={{ fontSize: 10.5 }}>
                                {currentResultExp.verdict.stop_reason}
                              </span>
                            )}
                          </div>
                          <p style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                            {currentResultExp.verdict?.recommendation}
                          </p>
                        </div>
                      </div>

                      <div className="card">
                        <div className="card-title">95% Bootstrap Confidence Interval (Δ)</div>
                        <BootstrapCIChart
                          lower={currentResultExp.statistical_verification?.bootstrap_ci_lower || 0}
                          upper={currentResultExp.statistical_verification?.bootstrap_ci_upper || 0}
                          mean={currentResultExp.statistical_verification?.mean_difference || 0}
                          crossesZero={currentResultExp.statistical_verification?.ci_crosses_zero}
                        />
                        <p style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 8 }}>
                          If the 95% interval overlaps the red Null (0.0) line, advantage is not statistically proven.
                        </p>
                      </div>
                    </div>

                    {/* Independent 3-Judge Verification Tribunal */}
                    {currentResultExp.verdict?.tribunal && (
                      <div className="card" style={{ marginBottom: 20 }}>
                        <div className="card-header-flex">
                          <div className="card-title">
                            <Scale size={17} color="#6f49d8" /> Independent 3-Judge Verification Tribunal ({activeDatasetId})
                          </div>
                          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                            <span
                              className={`badge ${
                                currentResultExp.verdict.tribunal.veto_triggered ||
                                currentResultExp.verdict.tribunal.quorum_status === 'REJECTED'
                                  ? 'badge-falsified'
                                  : currentResultExp.verdict.tribunal.quorum_status.includes('ENDORSE')
                                  ? 'badge-supported'
                                  : 'badge-inconclusive'
                              }`}
                            >
                              {currentResultExp.verdict.tribunal.quorum_status} ({currentResultExp.verdict.tribunal.endorse_count}/3 Endorse)
                            </span>
                            {currentResultExp.verdict.tribunal.veto_triggered && (
                              <span className="badge badge-falsified">SAFETY VETO TRIGGERED</span>
                            )}
                          </div>
                        </div>

                        <div className="tribunal-grid">
                          {(currentResultExp.verdict.tribunal.votes || []).map((v) => (
                            <div key={v.judge_id} className="judge-card">
                              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                                <strong style={{ fontSize: 13 }}>{v.judge_name}</strong>
                                <span
                                  className={`badge ${
                                    v.vote === 'ENDORSE'
                                      ? 'badge-supported'
                                      : v.vote === 'REJECT'
                                      ? 'badge-falsified'
                                      : 'badge-inconclusive'
                                  }`}
                                >
                                  {v.vote}
                                </span>
                              </div>
                              <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                                Confidence: {(v.confidence * 100).toFixed(0)}%
                              </div>
                              <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.45 }}>
                                {v.rationale}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Human Researcher Governance & Publisher Sign-Off */}
                    <div className="card" style={{ marginBottom: 20 }}>
                      <div className="card-header-flex">
                        <div className="card-title">
                          <UserCheck size={17} color="#2563eb" /> Human Researcher Governance &amp; Sign-Off
                        </div>
                        {(currentResultExp.human_reviews || []).length > 0 && (
                          <span className="badge badge-supported">
                            Latest: {currentResultExp.human_reviews[currentResultExp.human_reviews.length - 1].action}
                          </span>
                        )}
                      </div>
                      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center', marginBottom: (currentResultExp.human_reviews || []).length > 0 ? 12 : 0 }}>
                        <input
                          className="input"
                          style={{ flex: 1, minWidth: 220 }}
                          value={humanRationale}
                          onChange={(e) => setHumanRationale(e.target.value)}
                          placeholder="Publisher sign-off rationale or peer-review note (sealed in SHA-256 ledger)..."
                        />
                        <button
                          type="button"
                          className="btn btn-emerald"
                          disabled={submittingHuman}
                          onClick={() => handleHumanDecision('ENDORSED')}
                        >
                          <CheckCircle2 size={14} /> Endorse Claim
                        </button>
                        <button
                          type="button"
                          className="btn"
                          disabled={submittingHuman}
                          onClick={() => handleHumanDecision('NEEDS_REVISION')}
                        >
                          Request Revision
                        </button>
                        <button
                          type="button"
                          className="btn"
                          style={{ color: 'var(--crimson)', borderColor: '#f8cfca' }}
                          disabled={submittingHuman}
                          onClick={() => handleHumanDecision('REJECTED')}
                        >
                          <XCircle size={14} /> Publisher Veto
                        </button>
                      </div>
                      {(currentResultExp.human_reviews || []).length > 0 && (
                        <div className="table-wrap">
                          <table>
                            <thead>
                              <tr><th>Action</th><th>Publisher</th><th>Rationale</th><th>Ledger Digest</th></tr>
                            </thead>
                            <tbody>
                              {currentResultExp.human_reviews.map((hr) => (
                                <tr key={hr.id}>
                                  <td><span className="badge badge-info">{hr.action}</span></td>
                                  <td>{hr.reviewer_name}</td>
                                  <td>{hr.rationale || 'Recorded governance decision.'}</td>
                                  <td className="mono" style={{ fontSize: 11 }}>{(hr.ledger_hash || '').slice(0, 14)}…</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>

                    {(currentResultExp.verdict?.sub_hypotheses || []).length > 0 && (
                      <div className="card" style={{ marginBottom: 20 }}>
                        <div className="card-title">Sub-Hypothesis Decomposition Tree ({activeDatasetId})</div>
                        <div className="form-grid">
                          {currentResultExp.verdict.sub_hypotheses.map((sh) => (
                            <div key={sh.id} className="card" style={{ background: 'var(--bg-subtle)', padding: 14 }}>
                              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                                <span className="mono" style={{ fontSize: 12, color: 'var(--accent)', fontWeight: 700 }}>{sh.id}</span>
                                <span className={`badge ${sh.passed ? 'badge-supported' : 'badge-falsified'}`}>
                                  {sh.passed ? 'PASS' : 'FAIL'}
                                </span>
                              </div>
                              <div style={{ fontWeight: 700, fontSize: 13.5, marginBottom: 4 }}>{sh.title}</div>
                              <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-primary)', marginBottom: 6 }}>{sh.observed_value}</div>
                              <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{sh.rationale}</div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    <div className="grid-2">
                      <div className="card">
                        <div className="card-title">Single-Split Model Metrics ({activeDatasetId})</div>
                        <table>
                          <thead>
                            <tr>
                              <th>Role</th>
                              <th>Model</th>
                              {isRegExp ? (
                                <>
                                  <th>R²</th><th>RMSE</th><th>MAE</th>
                                </>
                              ) : (
                                <>
                                  <th>Accuracy</th><th>F1</th><th>ROC-AUC</th><th>ECE</th>
                                </>
                              )}
                            </tr>
                          </thead>
                          <tbody>
                            {(currentResultExp.model_results || []).map((mr) => (
                              <tr key={mr.role}>
                                <td className="mono" style={{ textTransform: 'uppercase', fontWeight: 700 }}>{mr.role}</td>
                                <td className="mono">{mr.model_name}</td>
                                {isRegExp ? (
                                  <>
                                    <td className="mono">{mr.r2_score != null ? mr.r2_score.toFixed(4) : mr.test_score.toFixed(4)}</td>
                                    <td className="mono">{mr.rmse != null ? mr.rmse.toFixed(3) : 'N/A'}</td>
                                    <td className="mono">{mr.mae != null ? mr.mae.toFixed(3) : 'N/A'}</td>
                                  </>
                                ) : (
                                  <>
                                    <td className="mono">{(mr.accuracy * 100).toFixed(2)}%</td>
                                    <td className="mono">{(mr.f1_score * 100).toFixed(2)}%</td>
                                    <td className="mono">{mr.roc_auc != null ? mr.roc_auc.toFixed(4) : 'N/A'}</td>
                                    <td className="mono">{mr.ece != null ? mr.ece.toFixed(4) : 'N/A'}</td>
                                  </>
                                )}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>

                      <div className="card">
                        <div className="card-title">Evidence Score Audit ({activeDatasetId})</div>
                        <table>
                          <thead>
                            <tr><th>Audit Entry</th><th>Category</th><th>Impact</th></tr>
                          </thead>
                          <tbody>
                            {(currentResultExp.verdict?.score_audit || []).map((item, idx) => (
                              <tr key={idx}>
                                <td>{item.reason}</td>
                                <td className="mono">{item.category}</td>
                                <td className="mono" style={{ fontWeight: 700, color: item.delta < 0 ? 'var(--crimson)' : 'var(--emerald)' }}>
                                  {item.delta > 0 ? `+${item.delta}` : item.delta}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    {currentResultExp.evidence?.iterations_history?.length > 1 && (
                      <div className="card">
                        <div className="card-title">Autonomous Auto-Remediation History ({activeDatasetId})</div>
                        <table>
                          <thead>
                            <tr><th>Iteration</th><th>Verdict</th><th>Score</th><th>Audits Passed</th><th>Fix Applied</th></tr>
                          </thead>
                          <tbody>
                            {currentResultExp.evidence.iterations_history.map((it) => (
                              <tr key={it.iteration}>
                                <td className="mono">Iteration {it.iteration}</td>
                                <td><VerdictBadge verdict={it.verdict} /></td>
                                <td className="mono">{it.reliability_score}/100</td>
                                <td className="mono">{it.passed_attacks}/{it.total_attacks}</td>
                                <td>{it.remediation_notes || 'Initial baseline experiment'}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </>
                )}

                {/* SUB-TAB 2: 15-VECTOR AUDITS & CHARTS */}
                {resultSubTab === 'audits' && (
                  <>
                    <div className="card" style={{ marginBottom: 20 }}>
                      <div className="card-header-flex">
                        <div className="card-title">
                          <ShieldAlert size={17} color="#c94a38" /> 15-Vector Audit Matrix for {activeDatasetId}
                        </div>
                        <span className="tool-pill tool-pill-mint">
                          {currentResultExp.adversarial_tests.filter((t) => t.passed).length}/{currentResultExp.adversarial_tests.length} Survived
                        </span>
                      </div>
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr><th>Audit Vector</th><th>Category</th><th>Severity</th><th>Status</th><th>Diagnostic Finding</th></tr>
                          </thead>
                          <tbody>
                            {currentResultExp.adversarial_tests.map((t) => (
                              <tr key={t.test_name}>
                                <td style={{ fontWeight: 600 }}>{t.test_name}</td>
                                <td className="mono" style={{ fontSize: 11.5 }}>{t.category || 'ADVERSARIAL'}</td>
                                <td>
                                  <span className={`badge ${t.severity === 'CRITICAL' ? 'badge-falsified' : 'badge-info'}`}>{t.severity}</span>
                                </td>
                                <td>
                                  {t.passed ? (
                                    <span className="badge badge-supported">SURVIVED</span>
                                  ) : (
                                    <span className="badge badge-falsified">CAUGHT FLAW</span>
                                  )}
                                </td>
                                <td style={{ color: t.passed ? 'var(--text-secondary)' : 'var(--crimson)', fontWeight: t.passed ? 400 : 600 }}>
                                  {t.failure_reason || 'Survived audit within strict thresholds.'}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    <div className="grid-2">
                      <div className="card">
                        <div className="card-title">10-Seed Split Stability ({activeDatasetId})</div>
                        <SeedComparisonChart records={seedTest?.details?.per_seed_records || []} />
                      </div>
                      <div className="card">
                        <div className="card-title">Gaussian Noise Stress Cliff ({activeDatasetId})</div>
                        <NoiseCurveChart curve={noiseTest?.details?.degradation_curve || []} />
                      </div>
                    </div>

                    <div className="grid-2">
                      {sliceTest && (
                        <div className="card">
                          <div className="card-title">Subgroup Slice Scan ({activeDatasetId})</div>
                          <table>
                            <thead><tr><th>Feature</th><th>Slice</th><th>N</th><th>Score</th><th>Drop</th></tr></thead>
                            <tbody>
                              {(sliceTest.details?.slices || []).slice(0, 6).map((s, idx) => (
                                <tr key={idx}>
                                  <td className="mono">{s.feature}</td>
                                  <td>{s.slice}</td>
                                  <td className="mono">{s.samples}</td>
                                  <td className="mono">{s.score}</td>
                                  <td className="mono" style={{ color: s.drop_vs_overall > 0.12 ? 'var(--crimson)' : 'var(--text-primary)' }}>
                                    {(s.drop_vs_overall * 100).toFixed(1)}%
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}

                      {shortcutTest && (
                        <div className="card">
                          <div className="card-title">Feature Attributions ({activeDatasetId})</div>
                          <table>
                            <thead><tr><th>Feature</th><th>Importance</th><th>Share</th></tr></thead>
                            <tbody>
                              {(shortcutTest.details?.attributions || []).slice(0, 6).map((a) => (
                                <tr key={a.feature}>
                                  <td className="mono">{a.feature}</td>
                                  <td className="mono">{a.importance}</td>
                                  <td className="mono" style={{ color: a.share_pct > 65 ? 'var(--crimson)' : 'var(--emerald)', fontWeight: 700 }}>
                                    {a.share_pct}%
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>

                    {driftTest && (
                      <div className="card" style={{ marginBottom: 20 }}>
                        <div className="card-title">Train-Test Covariate Drift ({activeDatasetId} · Max PSI: {driftTest.details?.max_psi ?? 0})</div>
                        <table>
                          <thead><tr><th>Feature</th><th>KS p</th><th>PSI</th><th>Norm Wasserstein</th><th>Status</th></tr></thead>
                          <tbody>
                            {(driftTest.details?.feature_reports || []).slice(0, 6).map((d) => (
                              <tr key={d.feature}>
                                <td className="mono">{d.feature}</td>
                                <td className="mono">{d.ks_pvalue}</td>
                                <td className="mono">{d.psi}</td>
                                <td className="mono">{d.norm_wasserstein}</td>
                                <td>
                                  <span className={`badge ${d.drifted ? 'badge-falsified' : 'badge-supported'}`}>
                                    {d.drifted ? 'DRIFTED' : 'STABLE'}
                                  </span>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {counterTest && (
                      <div className="card">
                        <div className="card-title">Counterexamples ({activeDatasetId})</div>
                        {counterTest.details?.top_counterexamples?.length > 0 ? (
                          <table>
                            <thead><tr><th>Sample</th><th>True</th><th>Predicted</th><th>Confidence</th></tr></thead>
                            <tbody>
                              {counterTest.details.top_counterexamples.map((cx, idx) => (
                                <tr key={idx}>
                                  <td className="mono">#{cx.sample_index}</td>
                                  <td className="mono">{cx.true_label}</td>
                                  <td className="mono" style={{ color: 'var(--crimson)', fontWeight: 700 }}>{cx.predicted_label}</td>
                                  <td className="mono">{(cx.confidence * 100).toFixed(1)}%</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        ) : (
                          <div className="empty-chart">Zero high-confidence counterexamples on {activeDatasetId}.</div>
                        )}
                      </div>
                    )}
                  </>
                )}

                {/* SUB-TAB 3: STATISTICS, POWER & E-VALUES */}
                {resultSubTab === 'stats' && (
                  <>
                    <div className="grid-2">
                      <div className="card">
                        <div className="card-title">POPPER Sequential E-Values ({activeDatasetId})</div>
                        <EValueTrajectoryChart
                          trajectory={currentResultExp.statistical_verification?.e_value_trajectory || []}
                          threshold={currentResultExp.statistical_verification?.e_value_threshold || 20}
                        />
                      </div>

                      <div className="card">
                        <div className="card-title">
                          {isRegExp ? `Regression Error Summary (${activeDatasetId})` : `Probability Calibration Curve (${activeDatasetId})`}
                        </div>
                        {isRegExp ? (
                          <div style={{ paddingTop: 10 }}>
                            <p style={{ fontSize: 13.5, color: 'var(--text-secondary)', marginBottom: 14 }}>
                              Regression predictions validated on <strong>{activeDatasetId}</strong>.
                            </p>
                            <table>
                              <tbody>
                                <tr><td>Challenger R² Score</td><td className="mono">{chalModelRes?.r2_score?.toFixed(4) ?? 'N/A'}</td></tr>
                                <tr><td>RMSE / MAE</td><td className="mono">{chalModelRes?.rmse?.toFixed(3)} / {chalModelRes?.mae?.toFixed(3)}</td></tr>
                                <tr><td>Heteroscedasticity Ratio</td><td className="mono">{chalModelRes?.residual_heteroscedasticity_ratio?.toFixed(3) ?? '1.000'}</td></tr>
                              </tbody>
                            </table>
                          </div>
                        ) : (
                          <CalibrationCurveChart bins={chalModelRes?.calibration_bins || []} />
                        )}
                      </div>
                    </div>

                    {currentResultExp.verdict?.uncertainty && (
                      <div className="card" style={{ marginBottom: 20 }}>
                        <div className="card-header-flex">
                          <div className="card-title">
                            Split Conformal Uncertainty Quantification ({activeDatasetId})
                          </div>
                          <span className="tool-pill tool-pill-mint">
                            Target {(currentResultExp.verdict.uncertainty.target_coverage * 100).toFixed(0)}% Coverage
                          </span>
                        </div>
                        <div className="kpi-grid" style={{ marginBottom: 12 }}>
                          <div className="card" style={{ background: 'var(--bg-subtle)' }}>
                            <div className="kpi-label">Empirical Coverage</div>
                            <div className="kpi-value">
                              {(currentResultExp.verdict.uncertainty.empirical_coverage * 100).toFixed(1)}%
                            </div>
                          </div>
                          <div className="card" style={{ background: 'var(--bg-subtle)' }}>
                            <div className="kpi-label">
                              {isRegExp ? 'Conformal Interval Width' : 'Avg Prediction Set Size'}
                            </div>
                            <div className="kpi-value">
                              {isRegExp
                                ? currentResultExp.verdict.uncertainty.avg_interval_width ?? 'N/A'
                                : currentResultExp.verdict.uncertainty.avg_set_size ?? '1.0'}
                            </div>
                          </div>
                          <div className="card" style={{ background: 'var(--bg-subtle)' }}>
                            <div className="kpi-label">Epistemic Uncertainty</div>
                            <div className="kpi-value">
                              {(currentResultExp.verdict.uncertainty.epistemic_uncertainty * 100).toFixed(1)}%
                            </div>
                          </div>
                          <div className="card" style={{ background: 'var(--bg-subtle)' }}>
                            <div className="kpi-label">Calibrated Verdict Confidence</div>
                            <div className="kpi-value">
                              {(currentResultExp.verdict.uncertainty.verdict_confidence * 100).toFixed(1)}%
                            </div>
                          </div>
                        </div>
                        <div>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: 'var(--text-secondary)' }}>
                            <span>Verdict Reliability Uncertainty Band (0–100)</span>
                            <span className="mono" style={{ fontWeight: 700, color: 'var(--text-primary)' }}>
                              [{currentResultExp.verdict.uncertainty.verdict_uncertainty_band?.[0]} –{' '}
                              {currentResultExp.verdict.uncertainty.verdict_uncertainty_band?.[1]}] / 100
                            </span>
                          </div>
                          <div className="uq-band-track">
                            <div
                              className="uq-band-fill"
                              style={{
                                left: `${currentResultExp.verdict.uncertainty.verdict_uncertainty_band?.[0] ?? 0}%`,
                                width: `${Math.max(
                                  2,
                                  (currentResultExp.verdict.uncertainty.verdict_uncertainty_band?.[1] ?? 100) -
                                    (currentResultExp.verdict.uncertainty.verdict_uncertainty_band?.[0] ?? 0)
                                )}%`,
                              }}
                            />
                            <div
                              className="uq-band-point"
                              style={{
                                left: `${Math.min(98, currentResultExp.verdict?.evidence_reliability_score ?? 50)}%`,
                              }}
                            />
                          </div>
                          {currentResultExp.verdict.uncertainty.stability_warning && (
                            <div className="alert-box alert-error" style={{ marginTop: 10, marginBottom: 0 }}>
                              {currentResultExp.verdict.uncertainty.stability_warning}
                            </div>
                          )}
                        </div>
                      </div>
                    )}

                    <div className="grid-2">
                      <div className="card">
                        <div className="card-title">Inferential Statistics &amp; MDE Power ({activeDatasetId})</div>
                        <table>
                          <tbody>
                            <tr>
                              <td>Baseline Mean ({currentResultExp.hypothesis?.baseline_model})</td>
                              <td className="mono">{isRegExp ? currentResultExp.statistical_verification?.baseline_mean?.toFixed(4) : `${(currentResultExp.statistical_verification?.baseline_mean * 100).toFixed(2)}%`}</td>
                            </tr>
                            <tr>
                              <td>Challenger Mean ({currentResultExp.hypothesis?.challenger_model})</td>
                              <td className="mono">{isRegExp ? currentResultExp.statistical_verification?.challenger_mean?.toFixed(4) : `${(currentResultExp.statistical_verification?.challenger_mean * 100).toFixed(2)}%`}</td>
                            </tr>
                            <tr>
                              <td>Mean Advantage (Δ)</td>
                              <td className="mono">{isRegExp ? currentResultExp.statistical_verification?.mean_difference?.toFixed(4) : `${(currentResultExp.statistical_verification?.mean_difference * 100).toFixed(2)}%`}</td>
                            </tr>
                            <tr>
                              <td>Paired t-test / Wilcoxon p</td>
                              <td className="mono">
                                {currentResultExp.statistical_verification?.p_value != null ? currentResultExp.statistical_verification.p_value.toExponential(2) : 'N/A'} /{' '}
                                {currentResultExp.statistical_verification?.wilcoxon_p_value != null ? currentResultExp.statistical_verification.wilcoxon_p_value.toExponential(2) : 'N/A'}
                              </td>
                            </tr>
                            <tr>
                              <td>Exact Sign-Flip p-value</td>
                              <td className="mono">
                                {currentResultExp.statistical_verification?.sign_flip_p_value != null
                                  ? `${currentResultExp.statistical_verification.sign_flip_p_value.toExponential(3)} (${currentResultExp.statistical_verification.sign_flip_method || 'exact'})`
                                  : 'N/A'}
                              </td>
                            </tr>
                            <tr>
                              <td>Holm-Bonferroni Adjusted p</td>
                              <td className="mono">
                                {currentResultExp.statistical_verification?.holm_adjusted_p_value != null
                                  ? currentResultExp.statistical_verification.holm_adjusted_p_value.toExponential(3)
                                  : 'N/A'}
                              </td>
                            </tr>
                            <tr>
                              <td>Cohen&apos;s d / Paired dz</td>
                              <td className="mono">{currentResultExp.statistical_verification?.cohens_d?.toFixed(3)} / {currentResultExp.statistical_verification?.cohens_dz?.toFixed(3) ?? '—'}</td>
                            </tr>
                            <tr>
                              <td>MDE (80% Power) / Achieved Power</td>
                              <td className="mono">
                                {currentResultExp.statistical_verification?.mde_80pct_power != null
                                  ? `${currentResultExp.statistical_verification.mde_80pct_power.toFixed(4)} (${((currentResultExp.statistical_verification.achieved_power || 0) * 100).toFixed(0)}%)`
                                  : 'N/A'}
                              </td>
                            </tr>
                            <tr>
                              <td>P(Challenger &gt; Baseline)</td>
                              <td className="mono">
                                {currentResultExp.statistical_verification?.probability_of_superiority != null
                                  ? `${(currentResultExp.statistical_verification.probability_of_superiority * 100).toFixed(1)}%`
                                  : 'N/A'}
                              </td>
                            </tr>
                          </tbody>
                        </table>
                      </div>

                      <div className="card">
                        <div className="card-title">Paired Seed Delta Distribution ({activeDatasetId})</div>
                        <FoldDeltaDistributionChart records={currentResultExp.statistical_verification?.per_seed_deltas || []} />
                      </div>
                    </div>
                  </>
                )}

                {/* SUB-TAB 4: PROVENANCE, KNOWLEDGE GRAPH & REPLAY */}
                {resultSubTab === 'provenance' && (
                  <>
                    <div className="card" style={{ marginBottom: 20 }}>
                      <div className="card-header-flex">
                        <div className="card-title">
                          <RotateCcw size={17} color="#2563eb" /> Deterministic Reproducibility Replay Engine ({activeDatasetId})
                        </div>
                        <button
                          type="button"
                          className="btn btn-primary"
                          onClick={handleReplayExperiment}
                          disabled={replaying}
                        >
                          <RotateCcw size={14} /> {replaying ? 'Replaying from Manifest...' : 'Replay & Verify Bit-Exactness'}
                        </button>
                      </div>
                      <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginBottom: replayResult ? 12 : 0 }}>
                        Reconstructs this run from archived dataset array fingerprints, exact random seeds, pinned parameters, and environment manifests.
                        {currentResultExp.verdict?.execution_manifest && (
                          <span className="mono" style={{ display: 'block', marginTop: 4, fontSize: 11.5 }}>
                            Array FP: {currentResultExp.verdict.execution_manifest.array_fingerprint || 'N/A'} ·
                            Python {currentResultExp.verdict.execution_manifest.environment?.python} ·
                            scikit-learn {currentResultExp.verdict.execution_manifest.environment?.scikit_learn}
                          </span>
                        )}
                      </div>
                      {replayResult && (
                        <div
                          className={`alert-box ${
                            replayResult.status === 'EXACT_MATCH'
                              ? 'alert-success'
                              : replayResult.verdict_match
                              ? 'alert-info'
                              : 'alert-error'
                          }`}
                          style={{ marginBottom: 0 }}
                        >
                          <strong>Replay Verdict: {replayResult.status}</strong> — Δ diff = {replayResult.delta_diff} ·
                          Ledger Root Match: <strong>{replayResult.exact_root_match ? 'EXACT' : 'DRIFT'}</strong> ·
                          Verdict Match: <strong>{replayResult.verdict_match ? 'YES' : 'NO'}</strong> ({replayResult.replay_duration_ms} ms)
                        </div>
                      )}
                    </div>

                    <HashLedgerPanel
                      entries={currentResultExp.verdict?.hash_ledger || []}
                      rootHash={currentResultExp.verdict?.hash_chain_root || ''}
                    />

                    <KnowledgeGraphView
                      graph={knowledgeGraph}
                      activeDatasetId={activeDatasetId}
                      scopeAll={kgScopeAll}
                      onToggleScope={() => setKgScopeAll((prev) => !prev)}
                      onRefresh={() => fetchKnowledgeGraph(activeDatasetId, kgScopeAll)}
                    />

                    {(currentResultExp.evidence?.tree_search_nodes || []).length > 0 && (
                      <div className="card" style={{ marginBottom: 20 }}>
                        <div className="card-title">Progressive Agentic Tree-Search ({activeDatasetId})</div>
                        <table>
                          <thead><tr><th>Node</th><th>Depth</th><th>Model</th><th>Scaler</th><th>CV Mean</th><th>Status</th></tr></thead>
                          <tbody>
                            {currentResultExp.evidence.tree_search_nodes.map((node) => (
                              <tr key={node.node_id}>
                                <td className="mono">{node.node_id}</td>
                                <td className="mono">D{node.depth}</td>
                                <td className="mono">{node.model_name}</td>
                                <td className="mono">{node.scaler_strategy}</td>
                                <td className="mono">{node.cv_mean}</td>
                                <td><span className="badge badge-info">{node.status}</span></td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {(currentResultExp.verdict?.reforms_checklist || []).length > 0 && (
                      <div className="card" style={{ marginBottom: 20 }}>
                        <div className="card-title">
                          32-Point REFORMS Checklist ({currentResultExp.verdict.reforms_score}/{currentResultExp.verdict.reforms_total} Passed · {activeDatasetId})
                        </div>
                        <div className="table-wrap" style={{ maxHeight: 340, overflowY: 'auto' }}>
                          <table>
                            <thead><tr><th>#</th><th>Module</th><th>Requirement</th><th>Status</th><th>Evidence</th></tr></thead>
                            <tbody>
                              {currentResultExp.verdict.reforms_checklist.map((item) => (
                                <tr key={item.item_id}>
                                  <td className="mono">{item.item_id}</td>
                                  <td className="mono" style={{ fontSize: 11.5 }}>{item.module}</td>
                                  <td>{item.question}</td>
                                  <td>
                                    <span className={`badge ${item.status === 'PASS' ? 'badge-supported' : item.status === 'WARN' ? 'badge-inconclusive' : 'badge-falsified'}`}>
                                      {item.status}
                                    </span>
                                  </td>
                                  <td style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{item.evidence}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}

                    <div className="card">
                      <div className="card-title">7-Agent Trace Timeline ({activeDatasetId})</div>
                      {(currentResultExp.evidence?.agent_trace || []).map((step, i) => (
                        <div key={i} className="timeline-step">
                          <div style={{ minWidth: 185 }}>
                            <div style={{ fontWeight: 700, fontSize: 13, color: 'var(--accent)' }}>{step.agent_name}</div>
                            <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>{step.duration_ms} ms</div>
                          </div>
                          <div>
                            <div style={{ fontWeight: 600, fontSize: 13.5 }}>{step.action}</div>
                            <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>{step.summary}</div>
                          </div>
                        </div>
                      ))}
                    </div>
                  </>
                )}

                {/* SUB-TAB 5: EXPORT REPORTS FOR DATASET */}
                {resultSubTab === 'reports' && (
                  <div className="card">
                    <div className="card-header-flex">
                      <div className="card-title">
                        <FileText size={17} color="#2563eb" /> Publication Reports for {activeDatasetId} ({currentResultExp.hypothesis?.id})
                      </div>
                      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                        <button className="btn btn-emerald" onClick={downloadReport}>
                          <Download size={15} /> Markdown (.md)
                        </button>
                        <button className="btn btn-primary" onClick={downloadLatex}>
                          <Download size={15} /> LaTeX (.tex)
                        </button>
                        <button className="btn btn-primary" onClick={downloadHtml} disabled={!currentResultExp.report_html}>
                          <Download size={15} /> HTML (.html)
                        </button>
                        <button className="btn" onClick={() => window.print()}>
                          <FileText size={15} /> Print / PDF
                        </button>
                      </div>
                    </div>

                    {currentResultExp.report_markdown ? (
                      <pre className="report-pre mono">{currentResultExp.report_markdown}</pre>
                    ) : (
                      <div className="empty-chart">No report text recorded for this run.</div>
                    )}
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {/* PAGE 4: BENCHMARK STUDIO */}
        {activePage === 'benchmark' && (
          <div>
            <div className="page-header">
              <div>
                <h1 className="page-title">Comparative Benchmark Studio</h1>
                <p className="page-subtitle">
                  Measures False Acceptance Rate (FAR) &amp; Flaw Detection comparing Standard Single-Split ML against PROOFLOOP ASVL.
                </p>
              </div>
              <button className="btn btn-primary btn-pill" onClick={handleRunBenchmark} disabled={runningBench}>
                <Award size={15} />
                {runningBench ? 'Running Comparative Benchmark...' : 'Run Live ASVL Benchmark'}
              </button>
            </div>

            {benchmarkData ? (
              <div className="card">
                <div className="card-title">
                  <Award size={17} color="#2f855a" /> Empirical Benchmark: Standard ML vs PROOFLOOP ASVL
                </div>
                <div className="kpi-grid">
                  <div className="card" style={{ background: 'var(--bg-subtle)' }}>
                    <div className="kpi-label">Standard ML False Acceptance</div>
                    <div className="kpi-value" style={{ color: 'var(--crimson)' }}>{benchmarkData.summary.standard_ml_far_pct}%</div>
                  </div>
                  <div className="card" style={{ background: 'var(--bg-subtle)' }}>
                    <div className="kpi-label">PROOFLOOP False Acceptance</div>
                    <div className="kpi-value" style={{ color: 'var(--emerald)' }}>{benchmarkData.summary.proofloop_asvl_far_pct}%</div>
                  </div>
                  <div className="card" style={{ background: 'var(--bg-subtle)' }}>
                    <div className="kpi-label">ASVL Flaw Detection</div>
                    <div className="kpi-value" style={{ color: 'var(--accent)' }}>{benchmarkData.summary.proofloop_asvl_detection_rate_pct}%</div>
                  </div>
                  <div className="card" style={{ background: 'var(--bg-subtle)' }}>
                    <div className="kpi-label">Verification Time</div>
                    <div className="kpi-value">{benchmarkData.summary.proofloop_asvl_avg_time_s}s</div>
                  </div>
                </div>

                {benchmarkData.scenario_breakdown?.length > 0 && (
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr><th>Scenario</th><th>Truth</th><th>Trials</th><th>Standard ML Errors</th><th>PROOFLOOP ASVL Errors</th></tr>
                      </thead>
                      <tbody>
                        {benchmarkData.scenario_breakdown.map((row) => (
                          <tr key={row.scenario}>
                            <td style={{ fontWeight: 600 }}>{row.scenario}</td>
                            <td>
                              <span className={`badge ${row.ground_truth === 'VALID' ? 'badge-supported' : 'badge-falsified'}`}>
                                {row.ground_truth}
                              </span>
                            </td>
                            <td className="mono">{row.trials}</td>
                            <td className="mono" style={{ color: row.standard_ml_errors > 0 ? 'var(--crimson)' : 'var(--emerald)', fontWeight: 700 }}>
                              {row.standard_ml_errors}
                            </td>
                            <td className="mono" style={{ color: row.proofloop_errors > 0 ? 'var(--crimson)' : 'var(--emerald)', fontWeight: 700 }}>
                              {row.proofloop_errors}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            ) : (
              <div className="card empty-chart">
                Click "Run Live ASVL Benchmark" to measure PROOFLOOP's flaw catch rate vs Standard ML.
              </div>
            )}
          </div>
        )}
      </main>

      <footer className="app-footer">
        <div
          className="switch-wrap"
          role="switch"
          aria-checked={showTooltips}
          tabIndex={0}
          onClick={() => setShowTooltips((v) => !v)}
          onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') setShowTooltips((v) => !v); }}
        >
          <span>Tooltips turn:</span>
          <span className={`switch-track ${showTooltips ? 'on' : ''}`}>
            <span className="switch-thumb" />
          </span>
          <span>{showTooltips ? 'on' : 'off'}</span>
        </div>
        <div>PROOFLOOP AI · Publisher Session ({publisher.email}) · Active Dataset: {activeDatasetId}</div>
        <div>7 Coordinated Agents Ready</div>
      </footer>
    </div>
  );
}
