const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

export async function fetchHealth() {
  try {
    const response = await fetch(`${API_BASE_URL}/health`);
    if (!response.ok) {
      throw new Error(`Health check failed (${response.status})`);
    }
    return await response.json();
  } catch (err) {
    throw new Error("Unable to connect to the analysis server.");
  }
}

export async function analyzeMri(file) {
  const formData = new FormData();
  formData.append("file", file);

  let response;
  try {
    response = await fetch(`${API_BASE_URL}/analyze`, {
      method: "POST",
      body: formData,
    });
  } catch {
    throw new Error("Unable to connect to the analysis server.");
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const detail =
      (payload && payload.detail) ||
      (response.status === 503
        ? "Analysis models are currently unavailable on the server."
        : "Please upload a valid MRI image.");
    throw new Error(detail);
  }

  return payload;
}
