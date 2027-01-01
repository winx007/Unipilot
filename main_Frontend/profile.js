renderNav("");
let profileImageUrl = "";
let cropState = null;

async function loadProfile() {
  try {
    const profile = await apiJson("/api/scheduler/profile");
    document.getElementById("profName").value = profile.name === "Student" ? "" : profile.name;
    if (profileImageUrl) URL.revokeObjectURL(profileImageUrl);
    profileImageUrl = "";
    if (profile.profile_image_url) {
      const response = await fetch(`${API_BASE}${profile.profile_image_url}`, { headers: authHeaders() });
      if (response.ok) profileImageUrl = URL.createObjectURL(await response.blob());
    }
    const displayName = profile.name && profile.name !== "Student" ? profile.name : (sessionStorage.getItem("unipilot_username") || "Student");
    const words = displayName.trim().split(/\s+/);
    const initials = `${words[0]?.[0] || ""}${words.length > 1 ? words[words.length - 1][0] : ""}`.toUpperCase();
    const avatar = document.getElementById("profileAvatar");
    avatar.innerHTML = profileImageUrl ? `<img src="${escapeHtml(profileImageUrl)}" alt="Profile photo" />` : `<span>${escapeHtml(initials)}</span>`;
    const shortcutAvatar = document.getElementById("globalProfileAvatar");
    if (shortcutAvatar) shortcutAvatar.innerHTML = profileImageUrl ? `<img src="${escapeHtml(profileImageUrl)}" alt="" />` : escapeHtml(initials);
    const shortcutName = document.getElementById("globalProfileName");
    if (shortcutName) shortcutName.textContent = displayName;
  } catch (error) { showActionError(error, "profileMessage"); }
}

async function saveProfileName() {
  const name = document.getElementById("profName").value.trim();
  if (!name) return showActionError(new Error("Name cannot be empty."), "profileMessage");
  try {
    await apiJson("/api/scheduler/profile", { method: "PUT", body: JSON.stringify({ name }) });
    document.getElementById("profileMessage").textContent = "Name saved.";
    await loadProfile();
  } catch (error) { showActionError(error, "profileMessage"); }
}

function openProfileCrop() {
  const input = document.getElementById("profileImageInput");
  if (!input.files.length) return;
  const image = new Image();
  const sourceUrl = URL.createObjectURL(input.files[0]);
  image.onload = () => {
    cropState = { image, sourceUrl, offsetX: 0, offsetY: 0, dragging: false, pointerX: 0, pointerY: 0 };
    document.getElementById("profileCropZoom").value = "1";
    document.getElementById("profileCropModal").hidden = false;
    drawProfileCrop();
  };
  image.onerror = () => { URL.revokeObjectURL(sourceUrl); input.value = ""; showActionError(new Error("Could not read this image."), "profileMessage"); };
  image.src = sourceUrl;
}

function drawProfileCrop() {
  if (!cropState) return;
  const canvas = document.getElementById("profileCropCanvas");
  const ctx = canvas.getContext("2d");
  const size = canvas.width;
  const zoom = Number(document.getElementById("profileCropZoom").value);
  const scale = Math.max(size / cropState.image.naturalWidth, size / cropState.image.naturalHeight) * zoom;
  const width = cropState.image.naturalWidth * scale;
  const height = cropState.image.naturalHeight * scale;
  cropState.offsetX = Math.max(-(width - size) / 2, Math.min((width - size) / 2, cropState.offsetX));
  cropState.offsetY = Math.max(-(height - size) / 2, Math.min((height - size) / 2, cropState.offsetY));
  ctx.clearRect(0, 0, size, size);
  ctx.drawImage(cropState.image, (size - width) / 2 + cropState.offsetX, (size - height) / 2 + cropState.offsetY, width, height);
}

function closeProfileCrop() {
  if (cropState?.sourceUrl) URL.revokeObjectURL(cropState.sourceUrl);
  cropState = null;
  document.getElementById("profileCropModal").hidden = true;
  document.getElementById("profileImageInput").value = "";
}

async function applyProfileCrop() {
  if (!cropState) return;
  const button = document.getElementById("applyProfileCropButton");
  button.disabled = true;
  try {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 512;
    const ctx = canvas.getContext("2d");
    const scale = 512 / 320;
    const width = cropState.image.naturalWidth * Math.max(320 / cropState.image.naturalWidth, 320 / cropState.image.naturalHeight) * Number(document.getElementById("profileCropZoom").value) * scale;
    const height = cropState.image.naturalHeight * Math.max(320 / cropState.image.naturalWidth, 320 / cropState.image.naturalHeight) * Number(document.getElementById("profileCropZoom").value) * scale;
    ctx.drawImage(cropState.image, (512 - width) / 2 + cropState.offsetX * scale, (512 - height) / 2 + cropState.offsetY * scale, width, height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!blob) throw new Error("Could not crop this image.");
    closeProfileCrop();
    const form = new FormData();
    form.append("file", blob, "profile.png");
    const response = await fetch(`${API_BASE}/api/scheduler/profile/image`, { method: "POST", headers: authHeaders(), body: form });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `Image upload failed (${response.status})`);
    await loadProfile();
    document.getElementById("profileMessage").textContent = "Profile photo updated.";
  } catch (error) { showActionError(error, "profileMessage"); }
  finally { button.disabled = false; }
}

const cropCanvas = document.getElementById("profileCropCanvas");
cropCanvas.addEventListener("pointerdown", (event) => {
  if (!cropState) return;
  cropState.dragging = true; cropState.pointerX = event.clientX; cropState.pointerY = event.clientY; cropCanvas.setPointerCapture(event.pointerId);
});
cropCanvas.addEventListener("pointermove", (event) => {
  if (!cropState?.dragging) return;
  const ratio = cropCanvas.width / cropCanvas.getBoundingClientRect().width;
  cropState.offsetX += (event.clientX - cropState.pointerX) * ratio; cropState.offsetY += (event.clientY - cropState.pointerY) * ratio;
  cropState.pointerX = event.clientX; cropState.pointerY = event.clientY; drawProfileCrop();
});
cropCanvas.addEventListener("pointerup", () => { if (cropState) cropState.dragging = false; });
cropCanvas.addEventListener("pointercancel", () => { if (cropState) cropState.dragging = false; });

async function removeProfileImage() {
  try {
    await apiJson("/api/scheduler/profile/image", { method: "DELETE" });
    await loadProfile();
    document.getElementById("profileMessage").textContent = "Profile photo removed.";
  } catch (error) { showActionError(error, "profileMessage"); }
}

loadProfile();
