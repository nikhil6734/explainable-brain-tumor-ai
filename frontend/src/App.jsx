import { useEffect, useState } from "react";
import { analyzeMri, fetchHealth } from "./api";

const ALLOWED_IMAGE_TYPES = new Set([
  "image/jpeg",
  "image/png",
  "image/bmp",
  "image/tiff",
]);
const ALLOWED_EXTENSIONS = /\.(jpe?g|png|bmp|tiff?)$/i;

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [segView, setSegView] = useState("all");
  const [serverStatus, setServerStatus] = useState(null);

  useEffect(() => {
    fetchHealth()
      .then((data) => setServerStatus(data))
      .catch(() => setServerStatus({ unreachable: true }));
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    setError("");
    setResult(null);

    if (!file) {
      setSelectedFile(null);
      setPreviewUrl(null);
      return;
    }

    const validType =
      ALLOWED_IMAGE_TYPES.has(file.type) || ALLOWED_EXTENSIONS.test(file.name);
    if (!validType) {
      setSelectedFile(null);
      setPreviewUrl(null);
      setError("Please upload a valid MRI image.");
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleAnalyze = async (event) => {
    event.preventDefault();
    if (!selectedFile) {
      setError("Please upload a valid MRI image.");
      return;
    }

    setLoading(true);
    setError("");
    try {
      const data = await analyzeMri(selectedFile);
      setResult(data);
      setSegView("all");
    } catch (err) {
      setResult(null);
      setError(err.message || "Unable to connect to the analysis server.");
    } finally {
      setLoading(false);
    }
  };

  const sortedProbabilities = result?.probabilities
    ? Object.entries(result.probabilities).sort((a, b) => b[1] - a[1])
    : [];

  return (
    <div className="page">
      <header className="header">
        <h1>Brain Tumor AI Analysis</h1>
        <p className="subtitle">
          Explainable MRI classification (Transfer Learning + Grad-CAM) &amp; U-Net tumor segmentation
        </p>
        {serverStatus?.unreachable && (
          <div className="status-banner status-error">
            Unable to connect to the analysis server.
          </div>
        )}
        {serverStatus &&
          !serverStatus.unreachable &&
          (!serverStatus.classifier_available || !serverStatus.segmentation_available) && (
            <div className="status-banner status-warn">
              Model status: Classifier{" "}
              {serverStatus.classifier_available ? "ready" : "unavailable"} | Segmentation{" "}
              {serverStatus.segmentation_available ? "ready" : "unavailable"}
            </div>
          )}
      </header>

      <main className="main">
        <section className="card upload-card">
          <h2>Upload MRI Scan</h2>
          <form onSubmit={handleAnalyze} className="upload-form">
            <label className="file-label" htmlFor="mri-file-input">
              <span>{selectedFile ? selectedFile.name : "Choose Image (.jpg, .png, .tif)"}</span>
              <input
                id="mri-file-input"
                type="file"
                accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff,image/*"
                onChange={handleFileChange}
              />
            </label>

            {previewUrl && (
              <div className="preview-box">
                <img src={previewUrl} alt="Selected MRI preview" className="preview-img" />
              </div>
            )}

            <button
              type="submit"
              className="analyze-btn"
              disabled={loading || !selectedFile}
            >
              {loading ? "Analyzing MRI..." : "Analyze MRI"}
            </button>
          </form>

          {loading && (
            <div className="state-box loading-box" role="status">
              <strong>Analyzing MRI...</strong>
              <span>This may take a few seconds.</span>
            </div>
          )}

          {error && (
            <div className="state-box error-box" role="alert">
              {error}
            </div>
          )}
        </section>

        {result && (
          <section className="results-stack">
            <div className="card summary-card">
              <h2>Analysis Result</h2>
              <div className="metrics-grid">
                <div className="metric-item">
                  <span className="metric-label">Prediction</span>
                  <span className="metric-value">{result.prediction}</span>
                </div>
                <div className="metric-item">
                  <span className="metric-label">Confidence</span>
                  <span className="metric-value">
                    {(result.confidence * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="metric-item">
                  <span className="metric-label">Tumor Detected</span>
                  <span
                    className={`metric-value badge ${
                      result.tumor_detected ? "badge-yes" : "badge-no"
                    }`}
                  >
                    {result.tumor_detected ? "YES" : "NO"}
                  </span>
                </div>
                <div className="metric-item">
                  <span className="metric-label">Tumor Area</span>
                  <span className="metric-value">
                    {result.tumor_area_pixels.toLocaleString()} pixels
                  </span>
                </div>
                <div className="metric-item">
                  <span className="metric-label">Classifier Model</span>
                  <span className="metric-value mono">{result.model.toUpperCase()}</span>
                </div>
                <div className="metric-item">
                  <span className="metric-label">Segmentation Model</span>
                  <span className="metric-value mono">{result.segmentation_model}</span>
                </div>
              </div>

              {sortedProbabilities.length > 0 && (
                <div className="prob-section">
                  <h3>Class Probabilities</h3>
                  <div className="prob-list">
                    {sortedProbabilities.map(([label, prob]) => (
                      <div key={label} className="prob-row">
                        <span className="prob-name">{label}</span>
                        <div className="prob-bar-track">
                          <div
                            className="prob-bar-fill"
                            style={{ width: `${Math.max(prob * 100, 1)}%` }}
                          />
                        </div>
                        <span className="prob-pct">{(prob * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            <div className="card visual-card">
              <h2>Grad-CAM Explainability</h2>
              <div className="two-col-grid">
                <figure className="image-panel">
                  <figcaption>Original MRI</figcaption>
                  <img src={result.original_image} alt="Original MRI scan" />
                </figure>
                <figure className="image-panel">
                  <figcaption>Grad-CAM Heatmap</figcaption>
                  <img src={result.gradcam_image} alt="Grad-CAM explanation overlay" />
                </figure>
              </div>
              <p className="note-text">{result.gradcam_note}</p>
            </div>

            <div className="card visual-card">
              <div className="seg-header">
                <h2>Tumor Segmentation (U-Net)</h2>
                <div className="view-tabs" role="tablist" aria-label="Segmentation views">
                  {[
                    { id: "all", label: "All Views" },
                    { id: "original", label: "Original" },
                    { id: "mask", label: "Mask" },
                    { id: "overlay", label: "Overlay" },
                  ].map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      className={`tab-btn ${segView === tab.id ? "active" : ""}`}
                      onClick={() => setSegView(tab.id)}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
              </div>

              {segView === "all" ? (
                <div className="three-col-grid">
                  <figure className="image-panel">
                    <figcaption>Original</figcaption>
                    <img src={result.original_image} alt="Original MRI" />
                  </figure>
                  <figure className="image-panel">
                    <figcaption>Mask</figcaption>
                    <img src={result.segmentation_mask} alt="Predicted tumor mask" />
                  </figure>
                  <figure className="image-panel">
                    <figcaption>Overlay</figcaption>
                    <img src={result.overlay_image} alt="Tumor segmentation overlay" />
                  </figure>
                </div>
              ) : (
                <div className="single-seg-view">
                  <figure className="image-panel single">
                    <figcaption>
                      {segView === "original"
                        ? "Original MRI"
                        : segView === "mask"
                        ? "Predicted Tumor Mask"
                        : "Tumor Segmentation Overlay"}
                    </figcaption>
                    <img
                      src={
                        segView === "original"
                          ? result.original_image
                          : segView === "mask"
                          ? result.segmentation_mask
                          : result.overlay_image
                      }
                      alt={`Segmentation ${segView} view`}
                    />
                  </figure>
                </div>
              )}
              <p className="note-text">
                Estimated mask area: {result.tumor_area_pixels.toLocaleString()} pixels (image
                resolution {result.image_width} × {result.image_height}). Pixel area from 2D
                images does not represent physical tumor volume.
              </p>
            </div>

            <div className="disclaimer-box">
              <strong>Disclaimer:</strong> {result.disclaimer}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
