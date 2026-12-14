import { useId } from 'react';
import {
  AlertCircle,
  Calendar,
  Loader2,
  Plane,
  RotateCcw,
  Send,
} from 'lucide-react';
import SearchableAirportSelect from '../components/SearchableAirportSelect';
import PredictionResults from '../components/PredictionResults';
import { useFlightPredictionForm } from '../hooks/useFlightPredictionForm';
import './FlightDataInput.css';

function FlightDataInput({ prefillRoute = null }) {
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
    <div className="flight-input-page">
      <div className="input-heading">
        <p className="eyebrow">FLIGHT MANAGEMENT</p>
        <h1>Flight Data Input</h1>
        <p>
          Enter flight information to run live delay and cancellation analysis.
        </p>
      </div>

      <div className="input-panel">
        <div className="input-panel-header">
          <div className="input-heading-icon">
            <Plane size={24} />
          </div>

          <div>
            <h2>Flight Information</h2>
            <p>
              {optionsLoading
                ? 'Loading U.S. airlines and routes...'
                : 'Select a valid U.S. carrier, origin, and destination route.'}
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
          <div className="input-section-title">
            <Plane size={18} />
            Basic Flight Details
          </div>

          <div className="input-grid">
            <div className="form-group">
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

            <div className="form-group">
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

            <div className="form-group">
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

            <div className="form-group">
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
          </div>

          <div className="input-section-title">
            <Calendar size={18} />
            Schedule Information
          </div>

          <div className="input-grid">
            <div className="form-group">
              <label htmlFor={`${formId}-flightDate`}>Flight Date</label>
              <input
                id={`${formId}-flightDate`}
                type="date"
                name="flightDate"
                value={formData.flightDate}
                onChange={handleFieldChange}
                required
              />
            </div>

            <div className="form-group">
              <label htmlFor={`${formId}-departureTime`}>
                Scheduled Departure
              </label>
              <input
                id={`${formId}-departureTime`}
                type="time"
                name="departureTime"
                value={formData.departureTime}
                onChange={handleFieldChange}
                required
              />
            </div>

            <div className="form-group">
              <label htmlFor={`${formId}-distance`}>Distance (Miles)</label>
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

            <div className="form-group">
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

          <div className="input-actions">
            <button
              type="button"
              className="reset-button"
              onClick={handleReset}
              disabled={loading}
            >
              <RotateCcw size={16} />
              Reset Form
            </button>

            <button
              type="submit"
              className="submit-button"
              disabled={loading || optionsLoading}
            >
              {loading ? (
                <>
                  <Loader2 size={17} className="spin" />
                  Predicting...
                </>
              ) : (
                <>
                  <Send size={17} />
                  Run Live Prediction
                </>
              )}
            </button>
          </div>
        </form>

        {error && (
          <div className="pred-error-box" role="alert" style={{ marginTop: 20 }}>
            <AlertCircle size={17} />
            <span>{error}</span>
          </div>
        )}

        {result && (
          <div style={{ marginTop: 24 }}>
            <PredictionResults
              result={result}
              flightNumber={formData.flightNumber}
              mode="delay"
            />
          </div>
        )}
      </div>
    </div>
  );
}

export default FlightDataInput;
