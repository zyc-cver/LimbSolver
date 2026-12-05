const button = document.querySelector("#copy-citation");
const citation = document.querySelector("#bibtex");
const status = document.querySelector("#copy-status");

if (navigator.clipboard?.writeText) {
  button.hidden = false;
  let reset;
  button.addEventListener("click", async () => {
    clearTimeout(reset);
    try {
      await navigator.clipboard.writeText(citation.textContent + "\n");
      button.textContent = "Copied";
      status.textContent = "BibTeX copied to clipboard.";
    } catch {
      button.textContent = "Copy failed";
      status.textContent = "Use Download BibTeX to save the citation.";
    }
    reset = setTimeout(() => {
      button.textContent = "Copy BibTeX";
      status.textContent = "";
    }, 3500);
  });
}
