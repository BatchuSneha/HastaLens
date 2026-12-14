// Recognize page: drag-and-drop or click to choose a photo, preview it, then submit the normal Django form.
(function () {
  const form = document.getElementById("upload-form");
  if (!form) return;
  const drop = document.getElementById("drop"), input = document.getElementById("image");
  const preview = document.getElementById("preview"), submit = document.getElementById("submit");
  const title = document.getElementById("drop-title"), sub = document.getElementById("drop-sub");
  const busy = document.getElementById("busy");

  function show(file) {
    if (!file) return;
    title.textContent = file.name;
    sub.textContent = `${(file.size / 1024 / 1024).toFixed(1)} MB · click or drop to change`;
    submit.disabled = false;
    drop.classList.add("has-file");
    // HEIC can't be previewed in most browsers; the server converts it.
    if (/image\/(jpeg|png|webp|gif|bmp)/.test(file.type)) {
      preview.src = URL.createObjectURL(file);
    } else {
      preview.removeAttribute("src");
      drop.classList.remove("has-file");
    }
  }

  input.addEventListener("change", () => show(input.files[0]));
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => {
    const f = e.dataTransfer.files[0];
    if (!f) return;
    const dt = new DataTransfer();
    dt.items.add(f);
    input.files = dt.files;
    show(f);
  });
  // Dropping a file anywhere on the page shouldn't navigate away from it.
  window.addEventListener("dragover", e => e.preventDefault());
  window.addEventListener("drop", e => e.preventDefault());
  form.addEventListener("submit", () => { submit.disabled = true; busy.hidden = false; });
})();
