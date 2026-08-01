import React, { useMemo } from 'react';
import { useAppContext, formatPercent, titleize } from '../App';
import { Sparkles, ArrowRightLeft, Info } from 'lucide-react';

export default function ModelPerformance() {
  const { metrics, features, ellipticMetrics } = useAppContext();

  // Exclude logistic regression as its performance is too low to be useful
  const modelEntries = Object.entries(metrics?.metrics || {}).filter(([name]) => name !== 'logistic_regression');
  const bestModelName = metrics?.best_model || 'random_forest';

  const maxImportance = features?.length
    ? Math.max(...features.map(f => f.importance))
    : 1;

  // Model display order: best model first, then GNN
  const sortedEntries = useMemo(() => {
    return [...modelEntries].sort(([a], [b]) => {
      if (a === bestModelName) return -1;
      if (b === bestModelName) return 1;
      return 0;
    });
  }, [modelEntries, bestModelName]);

  const renderMetricPills = (m) => {
    if (!m) return null;
    const pills = [
      { label: 'Precision', value: m.precision, desc: 'How many flagged cases were actually fraud' },
      { label: 'Recall', value: m.recall, desc: 'How many actual fraud cases were successfully caught' },
      { label: 'F1 Score', value: m.f1_score, desc: 'Balanced average of Precision and Recall' },
      { label: 'Avg Precision', value: m.average_precision, desc: 'Model precision across various thresholds' },
      { label: 'ROC-AUC', value: m.roc_auc, desc: 'Overall model separation power (closer to 100% is perfect)' },
    ];
    return (
      <div className="metrics-row">
        {pills.map(p => (
          <div className="metric-pill" key={p.label} title={p.desc}>
            <span className="metric-pill-label">{p.label}</span>
            <span className="metric-pill-value">{formatPercent(p.value)}</span>
          </div>
        ))}
      </div>
    );
  };

  const renderConfusionMatrix = (modelName, modelData, showExplanation = false) => {
    if (!modelData?.confusion_matrix) return null;
    const matrix = modelData.confusion_matrix;
    const TN = matrix[0][0];
    const FP = matrix[0][1];
    const FN = matrix[1][0];
    const TP = matrix[1][1];

    return (
      <div className="confusion-section" key={modelName}>
        <h3 className="confusion-title">Confusion Matrix — {titleize(modelName)} (FinGraph)</h3>
        <div className="confusion-grid">
          <div className="confusion-cell tn">
            <span className="confusion-label">True Negative (Normal transactions correctly approved)</span>
            <span className="confusion-value">{TN.toLocaleString()}</span>
          </div>
          <div className="confusion-cell fp">
            <span className="confusion-label">False Positive (Normal transactions flagged as fraud)</span>
            <span className="confusion-value">{FP.toLocaleString()}</span>
          </div>
          <div className="confusion-cell fn">
            <span className="confusion-label">False Negative (Fraudulent transactions missed)</span>
            <span className="confusion-value">{FN.toLocaleString()}</span>
          </div>
          <div className="confusion-cell tp">
            <span className="confusion-label">True Positive (Fraudulent transactions caught)</span>
            <span className="confusion-value">{TP.toLocaleString()}</span>
          </div>
        </div>
        {showExplanation && (
          <div className="explanation-text">
            <p>
              <strong>False Positive:</strong> Legitimate customer payments flagged by mistake. This causes customer friction and adds manual check overhead.
            </p>
            <p>
              <strong>False Negative:</strong> Real fraud that got past the model. This results in direct monetary losses for the financial institution.
            </p>
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="page-content page-enter">
      <h2 className="section-title">Model Performance</h2>
      <p className="section-subtitle">
        FinGraph Dataset (Local Bank Payments) Model Evaluation
      </p>

      {/* ── Model Comparison Cards ── */}
      <div className="model-comparison" style={{
        gridTemplateColumns: 'repeat(2, minmax(0, 1fr))'
      }}>
        {sortedEntries.map(([name, m]) => {
          const isBest = name === bestModelName;
          return (
            <div className={`model-card${isBest ? ' best' : ''}`} key={name}>
              <div className="model-name">{titleize(name)}</div>
              <span className={`model-tag ${isBest ? 'best' : 'comparison'}`}>
                {isBest ? 'Best Model' : 'GNN Model'}
              </span>
              {renderMetricPills(m)}
            </div>
          );
        })}
      </div>

      {/* ── Confusion Matrices ── */}
      {sortedEntries.map(([name, m]) => renderConfusionMatrix(name, m, name === bestModelName))}

      {/* ── Dataset Comparison: FinGraph vs Elliptic ── */}
      <div className="dash-card">
        <div className="card-header">
          <div>
            <span className="card-title" style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <ArrowRightLeft size={18} />
              Cross-Dataset Analysis: Why GNNs Matter
            </span>
            <p className="card-subtitle">
              Evaluating how network topology density affects Graph Neural Network performance
            </p>
          </div>
        </div>

        <div className="table-container">
          <table>
            <thead>
              <tr>
                <th>Property</th>
                <th>FinGraph (Payment Fraud)</th>
                <th>Elliptic (Bitcoin)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td style={{ fontWeight: 700, color: 'var(--text)' }}>Transactions</td>
                <td>{(metrics?.sample_rows || 200000).toLocaleString()}</td>
                <td>{ellipticMetrics ? ellipticMetrics.total_transactions?.toLocaleString() : '203,769'}</td>
              </tr>
              <tr>
                <td style={{ fontWeight: 700, color: 'var(--text)' }}>Graph Edges</td>
                <td style={{ color: 'var(--amber-text)' }}>Sparse — most accounts appear once</td>
                <td style={{ color: 'var(--green-text)' }}>{ellipticMetrics ? ellipticMetrics.edges?.toLocaleString() : '234,355'} dense connections</td>
              </tr>
              <tr>
                <td style={{ fontWeight: 700, color: 'var(--text)' }}>Fraud Rate</td>
                <td>{formatPercent(metrics?.fraud_rate_in_sample)}</td>
                <td>~2% (illicit wallets)</td>
              </tr>
              <tr>
                <td style={{ fontWeight: 700, color: 'var(--text)' }}>Best Model</td>
                <td>
                  <span className="risk-badge low">Random Forest</span>
                </td>
                <td>
                  <span className="risk-badge critical">GraphSAGE</span>
                </td>
              </tr>
              <tr>
                <td style={{ fontWeight: 700, color: 'var(--text)' }}>RF F1 Score</td>
                <td style={{ fontWeight: 700 }}>
                  {formatPercent(metrics?.metrics?.random_forest?.f1_score)}
                </td>
                <td>
                  {ellipticMetrics
                    ? formatPercent(ellipticMetrics.metrics?.random_forest?.f1_score)
                    : '—'}
                </td>
              </tr>
              <tr>
                <td style={{ fontWeight: 700, color: 'var(--text)' }}>GNN F1 Score</td>
                <td>
                  {formatPercent(metrics?.metrics?.graph_sage?.f1_score)}
                </td>
                <td style={{ fontWeight: 700 }}>
                  {ellipticMetrics
                    ? formatPercent(ellipticMetrics.metrics?.graph_sage?.f1_score)
                    : '—'}
                </td>
              </tr>
              <tr>
                <td style={{ fontWeight: 700, color: 'var(--text)' }}>Why?</td>
                <td style={{ color: 'var(--text-secondary)', fontSize: '0.82rem' }}>
                  One-shot account pairs → no neighborhood structure for GNN to learn from. Fraud signal lives in transaction features.
                </td>
                <td style={{ color: 'var(--text-secondary)', fontSize: '0.82rem' }}>
                  Dense multi-hop wallet chains → GNN aggregates neighbor signals across transaction flows to detect laundering patterns.
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        <div className="explanation-text" style={{ marginTop: '16px' }}>
          <p>
            <strong>Key Finding:</strong> Graph Neural Networks excel when transactions form dense, interconnected
            networks with repeated multi-hop connections between accounts. The Elliptic Bitcoin dataset provides
            this topology — wallets transact through chains of intermediaries, creating rich structural patterns
            that GNNs can exploit. In contrast, the FinGraph payment dataset features predominantly one-shot
            sender-receiver pairs, where traditional ML models capture fraud signals more effectively from
            tabular transaction features alone.
          </p>
        </div>
      </div>

      {/* ── Feature Importance ── */}
      <div className="dash-card">
        <div className="card-header">
          <span className="card-title" style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Sparkles size={18} />
            Feature Importance
          </span>
        </div>
        <div className="feature-chart">
          {(features || []).map((f, i) => {
            const pct = maxImportance > 0 ? (f.importance / maxImportance) * 100 : 0;
            return (
              <div className="feature-row" key={i}>
                <div className="feature-info">
                  <span className="feature-name">{f.feature}</span>
                  <span className="feature-pct">{formatPercent(f.importance)}</span>
                </div>
                <div className="feature-track">
                  <div className="feature-bar" style={{ width: `${pct}%` }} />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
