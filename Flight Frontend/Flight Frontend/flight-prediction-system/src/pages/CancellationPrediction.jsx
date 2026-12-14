import { useId } from 'react';
import {
  AlertCircle,
  CalendarDays,
  Clock,
  Info,
  Loader2,
  Plane,
  RotateCcw,
  Search,
  ShieldAlert,
  XCircle,
} from 'lucide-react';

import SearchableAirportSelect from '../components/SearchableAirportSelect';
import PredictionResults from '../components/PredictionResults';
import { useFlightPredictionForm } from '../hooks/useFlightPredictionForm';
import './CancellationPrediction.css';

function CancellationPrediction({ prefillRoute = null }) {
  const formId = useId();
  const {
    formData,
    airlines,
    originOptions,
    destinationOptions,
    optionsLoading,
    optionsError,
    loading,
    error,
    result,
    handleFieldChange,
    handleOriginChange,
    handleDestinationChange,
    handleSubmit,
    handleReset,
  } = useFlightPredictionForm(prefillRoute);

  return (
    <div className="cancellation-page">
      {/* PAGE HEADING */}
      <div className="cancellation-heading">
        <div>
          <span className="cancellation-label">PREDICTION CENTER</span>
          <h1>Flight Cancellation Prediction</h1>
          <p>
            Evaluate flight cancellation risk and composite disruption exposure
            using trained XGBoost classifiers.
          </p>
        </div>

        <div className="cancellation-heading-icon">
          <XCircle size={30} />
        </div>
      </div>

      {/* INFORMATION BANNER */}
      <div className="cancellation-info-banner">
        <div className="cancellation-info-icon">
          <Info size={20} />
        </div>

        <div>
          <h3>Cancellation Risk Analysis</h3>
          <p>
            Select an airline, origin, destination, date, and departure time to
            compute prior-adjusted cancellation probability against the
            high-alert threshold (~8.1%) alongside delay severity and DOT delay
            drivers.
          </p>
        </div>
      </div>

      {/* MAIN CONTENT */}
      <div className="cancellation-content">
        {/* INPUT FORM */}
        <div className="cancellation-form-card">
          <div className="cancellation-card-heading">
            <div className="cancellation-card-icon">
              <Plane size={21} />
            </div>

            <div>
              <h2>Flight Information</h2>
              <p>
                {optionsLoading
                  ? 'Loading U.S. airlines and routes...'
                  : `${originOptions.length} origin airports indexed`}
              </p>
            </div>
          </div>

          {optionsError && (
            <div className="pred-error-box" role="alert">
              <AlertCircle size={17} />
              <span>{optionsError}</span>
            </div>
          )}

          <form onSubmit={handleSubmit}>
            <div className="cancellation-form-grid">
              {/* AIRLINE */}
              <div className="cancellation-field">
                <label htmlFor={`${formId}-airline`}>Airline</label>
                <select
                  id={`${formId}-airline`}
                  name="airline"
                  value={formData.airline}
                  onChange={handleFieldChange}
                  disabled={optionsLoading}
                  required
                >
                  <option value="">
                    {optionsLoading ? 'Loading airlines...' : 'Select Airline'}
                  </option>
                  {airlines.map((a) => (
                    <option key={a.code} value={a.code}>
                      {a.name} ({a.code})
                    </option>
                  ))}
                </select>
              </div>

              {/* FLIGHT NUMBER */}
              <div className="cancellation-field">
                <label htmlFor={`${formId}-flightNumber`}>
                  Flight Number (Optional)
                </label>
                <input
                  id={`${formId}-flightNumber`}
                  type="text"
                  name="flightNumber"
                  placeholder="e.g. UA102"
                  value={formData.flightNumber}
                  onChange={handleFieldChange}
                />
              </div>

              {/* ORIGIN */}
              <div className="cancellation-field">
                <SearchableAirportSelect
                  id={`${formId}-origin`}
                  name="origin"
                  label="Origin Airport (IATA)"
                  value={formData.origin}
                  options={originOptions}
                  onChange={handleOriginChange}
                  placeholder={optionsLoading ? 'Loading...' : 'Search e.g. ORD'}
                  disabled={optionsLoading}
                  accentColor="red"
                  required
                />
              </div>

              {/* DESTINATION */}
              <div className="cancellation-field">
                <SearchableAirportSelect
                  id={`${formId}-destination`}
                  name="destination"
                  label="Destination Airport (IATA)"
                  value={formData.destination}
                  options={destinationOptions}
                  onChange={handleDestinationChange}
                  placeholder={
                    !formData.origin
                      ? 'Select origin first'
                      : `Search ${destinationOptions.length} routes`
                  }
                  disabled={optionsLoading || !formData.origin}
                  accentColor="red"
                  required
                />
              </div>

              {/* DATE */}
              <div className="cancellation-field">
                <label htmlFor={`${formId}-flightDate`}>Flight Date</label>
                <div className="cancellation-input-icon">
                  <CalendarDays size={17} />
                  <input
                    id={`${formId}-flightDate`}
                    type="date"
                    name="flightDate"
                    value={formData.flightDate}
                    onChange={handleFieldChange}
                    required
                  />
                </div>
              </div>

              {/* DEPARTURE TIME */}
              <div className="cancellation-field">
                <label htmlFor={`${formId}-departureTime`}>
                  Scheduled Departure
                </label>
                <div className="cancellation-input-icon">
                  <Clock size={17} />
                  <input
                    id={`${formId}-departureTime`}
                    type="time"
                    name="departureTime"
                    value={formData.departureTime}
                    onChange={handleFieldChange}
                    required
                  />
                </div>
              </div>

              {/* DISTANCE */}
              <div className="cancellation-field">
                <label htmlFor={`${formId}-distance`}>
                  Flight Distance (Miles)
                </label>
                <input
                  id={`${formId}-distance`}
                  type="number"
                  name="distance"
                  placeholder="Auto-filled by route"
                  min="1"
                  value={formData.distance}
                  onChange={handleFieldChange}
                  readOnly
                />
              </div>

              {/* DAY */}
              <div className="cancellation-field">
                <label htmlFor={`${formId}-dayOfWeek`}>Day of Week</label>
                <input
                  id={`${formId}-dayOfWeek`}
                  type="text"
                  name="dayOfWeek"
                  placeholder="Auto-filled from date"
                  value={formData.dayOfWeek}
                  readOnly
                />
              </div>
            </div>

            {/* BUTTONS */}
            <div className="cancellation-form-actions">
              <button
                type="button"
                className="cancellation-reset-btn"
                onClick={handleReset}
                disabled={loading}
              >
                <RotateCcw size={17} />
                Reset
              </button>

              <button
                type="submit"
                className="cancellation-predict-btn"
                disabled={loading || optionsLoading}
              >
                {loading ? (
                  <>
                    <Loader2 size={18} className="spin" />
                    Analyzing...
                  </>
                ) : (
                  <>
                    <Search size={18} />
                    Analyze Cancellation Risk
                  </>
                )}
              </button>
            </div>
          </form>
        </div>

        {/* RESULT CARD */}
        <div className="cancellation-result-card">
          <div className="cancellation-result-icon">
            <ShieldAlert size={25} />
          </div>

          <h2>Prediction Result</h2>

          {error && (
            <div className="pred-error-box" role="alert">
              <AlertCircle size={17} />
              <span>{error}</span>
            </div>
          )}

          {loading ? (
            <div className="cancellation-empty-state">
              <Loader2 size={38} className="spin" />
              <h3>Evaluating Cancellation Risk</h3>
              <p>
                Running XGBoost cancellation, delay, and evidence models...
              </p>
            </div>
          ) : !result ? (
            <>
              <div className="cancellation-empty-state">
                <XCircle size={43} />
                <h3>Awaiting Flight Details</h3>
                <p>
                  Submit flight information to view the live cancellation
                  prediction and disruption risk score.
                </p>
              </div>

              <div className="cancellation-result-note">
                <Info size={16} />
                <span>Connected to FastAPI XGBoost inference engine.</span>
              </div>
            </>
          ) : (
            <PredictionResults
              result={result}
              flightNumber={formData.flightNumber}
              mode="cancellation"
            />
          )}
        </div>
      </div>
    </div>
  );
}

export default CancellationPrediction;
