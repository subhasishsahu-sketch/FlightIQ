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
  TrendingUp,
} from 'lucide-react';

import SearchableAirportSelect from '../components/SearchableAirportSelect';
import PredictionResults from '../components/PredictionResults';
import { useFlightPredictionForm } from '../hooks/useFlightPredictionForm';
import './DelayPrediction.css';

function DelayPrediction({ prefillRoute = null }) {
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
    <div className="delay-page">
      {/* Page Heading */}
      <div className="delay-heading">
        <div>
          <span className="delay-label">PREDICTION CENTER</span>
          <h1>Flight Delay Prediction</h1>
          <p>
            Analyze U.S. commercial flight schedules with calibrated XGBoost
            delay, duration, and risk models.
          </p>
        </div>

        <div className="delay-heading-icon">
          <Clock size={30} />
        </div>
      </div>

      {/* Information Banner */}
      <div className="delay-info-banner">
        <div className="delay-info-icon">
          <Info size={20} />
        </div>

        <div>
          <h3>How does it work?</h3>
          <p>
            Select a valid U.S. airline and route. The backend automatically
            hydrates 15 pre-flight schedule, route speed, and airport
            congestion features to predict delay probability, duration window,
            and counterfactual risk drivers.
          </p>
        </div>
      </div>

      {/* Main Content */}
      <div className="delay-content">
        {/* Input Form */}
        <div className="delay-form-card">
          <div className="delay-card-heading">
            <div className="delay-card-icon">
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
            <div className="delay-form-grid">
              {/* Airline */}
              <div className="delay-field">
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

              {/* Flight Number (optional display label) */}
              <div className="delay-field">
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

              {/* Origin */}
              <div className="delay-field">
                <SearchableAirportSelect
                  id={`${formId}-origin`}
                  name="origin"
                  label="Origin Airport (IATA)"
                  value={formData.origin}
                  options={originOptions}
                  onChange={handleOriginChange}
                  placeholder={optionsLoading ? 'Loading...' : 'Search e.g. ORD'}
                  disabled={optionsLoading}
                  required
                />
              </div>

              {/* Destination */}
              <div className="delay-field">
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
                  required
                />
              </div>

              {/* Date */}
              <div className="delay-field">
                <label htmlFor={`${formId}-flightDate`}>Flight Date</label>
                <div className="delay-input-icon">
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

              {/* Departure Time */}
              <div className="delay-field">
                <label htmlFor={`${formId}-departureTime`}>
                  Scheduled Departure
                </label>
                <div className="delay-input-icon">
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

              {/* Distance (auto-filled from route_stats) */}
              <div className="delay-field">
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

              {/* Day of Week (auto-synced from flightDate) */}
              <div className="delay-field">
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

            {/* Buttons */}
            <div className="delay-form-actions">
              <button
                type="button"
                className="delay-reset-btn"
                onClick={handleReset}
                disabled={loading}
              >
                <RotateCcw size={17} />
                Reset
              </button>

              <button
                type="submit"
                className="delay-predict-btn"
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
                    Analyze Flight
                  </>
                )}
              </button>
            </div>
          </form>
        </div>

        {/* Prediction Result */}
        <div className="delay-result-card">
          <div className="delay-result-icon">
            <TrendingUp size={25} />
          </div>

          <h2>Prediction Result</h2>

          {error && (
            <div className="pred-error-box" role="alert">
              <AlertCircle size={17} />
              <span>{error}</span>
            </div>
          )}

          {loading ? (
            <div className="delay-empty-state">
              <Loader2 size={38} className="spin" />
              <h3>Running XGBoost Inference</h3>
              <p>
                Hydrating route congestion features and counterfactual what-if
                drivers...
              </p>
            </div>
          ) : !result ? (
            <>
              <div className="delay-empty-state">
                <Plane size={42} />
                <h3>Awaiting Flight Details</h3>
                <p>
                  Submit a valid U.S. flight schedule to view live delay
                  probability, duration window, and risk drivers.
                </p>
              </div>

              <div className="delay-result-note">
                <Info size={16} />
                <span>
                  Connected to FastAPI XGBoost inference engine.
                </span>
              </div>
            </>
          ) : (
            <PredictionResults
              result={result}
              flightNumber={formData.flightNumber}
              mode="delay"
            />
          )}
        </div>
      </div>
    </div>
  );
}

export default DelayPrediction;
