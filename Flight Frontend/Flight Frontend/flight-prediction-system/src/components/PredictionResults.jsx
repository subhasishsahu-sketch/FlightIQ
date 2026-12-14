import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Gauge,
  ShieldAlert,
  TrendingUp,
  XCircle,
} from 'lucide-react';
import './PredictionResults.css';

const DOT_CAUSE_LABELS = {
  LATE_AIRCRAFT_DELAY: 'Late Aircraft',
  AIR_SYSTEM_DELAY: 'Air System / NAS',
  AIRLINE_DELAY: 'Carrier / Airline',
  WEATHER_DELAY: 'Weather',
  SECURITY_DELAY: 'Security',
};

function getRiskTierClass(tier) {
  if (tier === 'High') return 'tier-high';
  if (tier === 'Moderate') return 'tier-moderate';
  return 'tier-low';
}

function getSeverityClass(tier) {
  if (tier === 'Severe') return 'tier-high';
  if (tier === 'Moderate') return 'tier-moderate';
  return 'tier-low';
}

function PredictionResults({ result, flightNumber = '', mode = 'delay' }) {
  if (!result) return null;

  const {
    flight,
    delay_probability_pct,
    is_delayed_prediction,
    delay_threshold = 0.24,
    expected_delay_window,
    delay_severity_tier,
    cancellation_risk_pct,
    high_cancellation_alert,
    cancel_threshold = 0.081,
    flight_risk_score,
    risk_tier,
    prediction_confidence_pct,
    historical_sample_size,
    counterfactual_drivers = [],
    historical_dot_causes = {},
    cause_scope,
  } = result;

  const formattedRiskScore = Number(flight_risk_score).toFixed(1);
  const delayThresholdPct = (Number(delay_threshold) * 100).toFixed(1);
  const cancelThresholdPct = (Number(cancel_threshold) * 100).toFixed(1);
  const formattedCancelPct = Number(cancellation_risk_pct).toFixed(1);
  const delayWindowLabel = is_delayed_prediction
    ? 'Expected Delay Window'
    : 'Expected Window (If Delayed)';
  const delaySeverityPillClass = is_delayed_prediction
    ? getSeverityClass(delay_severity_tier)
    : 'tier-neutral';

  const causeEntries = Object.entries(historical_dot_causes);
  const maxCauseMins = Math.max(
    1,
    ...causeEntries.map(([, val]) => Number(val) || 0)
  );

  return (
    <div className="pred-results" aria-live="polite" role="status">
      {/* Header Summary Strip */}
      <div className="pred-route-header">
        <div>
          <span className="pred-route-code">
            {flight.origin} → {flight.destination}
          </span>
          <p className="pred-route-meta">
            {flight.airline_name} ({flight.airline})
            {flightNumber ? ` • ${flightNumber.toUpperCase()}` : ''} •{' '}
            {flight.flight_date} at {String(flight.dep_hour).padStart(2, '0')}:00
          </p>
        </div>

        <span className={`pred-tier-badge ${getRiskTierClass(risk_tier)}`}>
          {risk_tier} Risk ({formattedRiskScore}/100)
        </span>
      </div>

      {/* Primary KPI Grid */}
      <div className="pred-kpi-grid">
        {mode === 'cancellation' ? (
          <>
            <div className="pred-kpi-card highlight-red">
              <div className="pred-kpi-top">
                <span>Cancellation Risk</span>
                {high_cancellation_alert ? (
                  <XCircle size={16} className="icon-danger" />
                ) : (
                  <CheckCircle2 size={16} className="icon-ok" />
                )}
              </div>
              <strong>{formattedCancelPct}%</strong>
              <small
                className={high_cancellation_alert ? 'text-danger' : 'text-ok'}
              >
                {high_cancellation_alert
                  ? `High Cancellation Alert (≥ ${cancelThresholdPct}%)`
                  : `Normal Risk (< ${cancelThresholdPct}%, prior-adjusted)`}
              </small>
            </div>

            <div className="pred-kpi-card">
              <div className="pred-kpi-top">
                <span>Delay Probability</span>
                <Clock size={16} className="icon-blue" />
              </div>
              <strong>{delay_probability_pct}%</strong>
              <small>
                {is_delayed_prediction
                  ? `Delay Predicted (≥ ${delayThresholdPct}%)`
                  : `Likely On-Time (< ${delayThresholdPct}%)`}
              </small>
            </div>
          </>
        ) : (
          <>
            <div className="pred-kpi-card highlight-blue">
              <div className="pred-kpi-top">
                <span>Delay Probability</span>
                <Clock size={16} className="icon-blue" />
              </div>
              <strong>{delay_probability_pct}%</strong>
              <small
                className={is_delayed_prediction ? 'text-warn' : 'text-ok'}
              >
                {is_delayed_prediction
                  ? `Delay Predicted (≥ ${delayThresholdPct}%)`
                  : `Likely On-Time (< ${delayThresholdPct}%)`}
              </small>
            </div>

            <div className="pred-kpi-card">
              <div className="pred-kpi-top">
                <span>{delayWindowLabel}</span>
                <TrendingUp size={16} className="icon-blue" />
              </div>
              <strong>{expected_delay_window}</strong>
              <small>
                Severity:{' '}
                <span className={`inline-pill ${delaySeverityPillClass}`}>
                  {delay_severity_tier}
                </span>
              </small>
            </div>
          </>
        )}

        <div className="pred-kpi-card">
          <div className="pred-kpi-top">
            <span>Composite Risk Score</span>
            <Activity size={16} className="icon-blue" />
          </div>
          <strong>{formattedRiskScore} / 100</strong>
          <small>{risk_tier} Overall Flight Risk</small>
        </div>

        <div className="pred-kpi-card">
          <div className="pred-kpi-top">
            <span>Prediction Confidence</span>
            <Gauge size={16} className="icon-ok" />
          </div>
          <strong>{prediction_confidence_pct}%</strong>
          <small>{historical_sample_size.toLocaleString()} historical flights</small>
        </div>
      </div>

      {/* Secondary Cross-Metric Bar */}
      <div className="pred-secondary-bar">
        {mode === 'cancellation' ? (
          <div>
            <span>{delayWindowLabel}</span>
            <strong>
              {expected_delay_window} ({delay_severity_tier})
            </strong>
          </div>
        ) : (
          <div>
            <span>Cancellation Risk</span>
            <strong
              className={high_cancellation_alert ? 'text-danger' : undefined}
            >
              {formattedCancelPct}%{' '}
              {high_cancellation_alert ? '• HIGH ALERT' : '• Normal'}
            </strong>
          </div>
        )}
        <div>
          <span>Route Distance / Duration</span>
          <strong>
            {flight.distance_miles.toLocaleString()} mi •{' '}
            {Math.round(flight.scheduled_time_mins)} mins
          </strong>
        </div>
      </div>

      {/* Evidence Engine: Counterfactual Drivers */}
      <div className="pred-section">
        <div className="pred-section-title">
          <AlertTriangle size={15} />
          <h4>Counterfactual Risk Drivers</h4>
        </div>

        {counterfactual_drivers.length === 0 ? (
          <p className="pred-empty-note">
            No elevated schedule or congestion factors exceeded baseline risk
            thresholds (+1.5% risk or +2.0 mins) for this flight.
          </p>
        ) : (
          <div className="pred-drivers-list">
            {counterfactual_drivers.map((driver) => (
              <div key={driver.feature} className="pred-driver-item">
                <div className="pred-driver-info">
                  <strong>{driver.label}</strong>
                  <span>
                    {driver.actual_value} vs. {driver.baseline_value} baseline
                  </span>
                </div>
                <div className="pred-driver-impacts">
                  {driver.risk_impact_pct >= 1.5 && (
                    <span className="impact-badge risk">
                      +{driver.risk_impact_pct}% risk
                    </span>
                  )}
                  {driver.delay_minutes_impact >= 2.0 && (
                    <span className="impact-badge mins">
                      +{driver.delay_minutes_impact}m delay
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Evidence Engine: Historical DOT Delay Causes */}
      <div className="pred-section">
        <div className="pred-section-title">
          <ShieldAlert size={15} />
          <h4>
            Historical DOT Delay Causes (
            {cause_scope ||
              `${flight.origin} Hub, ${String(flight.dep_hour).padStart(
                2,
                '0'
              )}:00`}
            )
          </h4>
        </div>

        {causeEntries.length === 0 ? (
          <p className="pred-empty-note">
            No historical DOT delay breakdown available for this hub window.
          </p>
        ) : (
          <div className="pred-causes-list">
            {causeEntries.map(([key, avgMins]) => {
              const pct = Math.min(100, (Number(avgMins) / maxCauseMins) * 100);
              return (
                <div key={key} className="pred-cause-row">
                  <div className="pred-cause-labels">
                    <span>{DOT_CAUSE_LABELS[key] || key}</span>
                    <strong>{Number(avgMins).toFixed(2)} mins</strong>
                  </div>
                  <div className="pred-cause-track">
                    <div
                      className="pred-cause-fill"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

export default PredictionResults;
