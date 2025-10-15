// Demo JS: presets, spinner, local history
(function () {
  function qs(s) {
    return document.querySelector(s);
  }
  function qsa(s) {
    return document.querySelectorAll(s);
  }

  const form = qs("#predict-form");
  const btn = qs("#predict-btn");
  const btnText = qs("#btn-text");
  const spinner = qs("#btn-spinner");
  const presets = qsa(".preset-btn");
  const historyList = qs("#history-list");
  const clearBtn = qs('#clear-history');

  // Preset definitions (order of form fields must match server)
  const PRESETS = {
    normal: [2, 120, 70, 20, 79, 25.6, 0.5, 30],
    diabetic: [6, 200, 90, 35, 200, 40.5, 1.2, 55],
    low: [0, 90, 60, 10, 30, 20.0, 0.2, 22],
  };

  // Populate presets
  presets.forEach((btn) =>
    btn.addEventListener("click", (e) => {
      const key = e.currentTarget.dataset.preset;
      const values = PRESETS[key];
      if (!values) return;
      const inputs = Array.from(form.querySelectorAll("input"));
      inputs.forEach((inp, i) => (inp.value = values[i]));
    })
  );

  // Local history helpers
  function loadHistory() {
    const raw = localStorage.getItem("demo_history");
    return raw ? JSON.parse(raw) : [];
  }
  function saveHistory(history) {
    localStorage.setItem("demo_history", JSON.stringify(history));
  }
  function addHistory(entry) {
    const history = loadHistory();
    history.unshift(entry);
    saveHistory(history.slice(0, 10));
    renderHistory();
  }
  function renderHistory() {
    const history = loadHistory();
    historyList.innerHTML = "";
    history.forEach((h) => {
      const li = document.createElement("li");
      li.className = "list-group-item history-entry";
      li.innerHTML = `<div class='d-flex justify-content-between'><div>${h.result}</div><div class='text-muted small'>${h.time}</div></div><div class='small text-muted'>Prob: ${h.prob}%</div>`;
      historyList.appendChild(li);
    });
  }

  // Hook form submit to show spinner (the server will reload page with result)
  form.addEventListener("submit", () => {
    btn.disabled = true;
    btnText.textContent = "Predicting...";
    spinner.style.display = "inline-block";
    // After submit, page will reload; store last inputs
    const inputs = Array.from(form.querySelectorAll("input")).map(
      (i) => i.value
    );
    localStorage.setItem("last_inputs", JSON.stringify(inputs));
  });

  // On page load, re-populate last inputs
  window.addEventListener("load", () => {
    const last = localStorage.getItem("last_inputs");
    if (last) {
      try {
        const vals = JSON.parse(last);
        const inputs = Array.from(form.querySelectorAll("input"));
        inputs.forEach((inp, i) => {
          if (vals[i] !== undefined) inp.value = vals[i];
        });
      } catch (e) {}
    }
    // If a prediction result exists in the page, push it to history
    const resultTextEl = document.getElementById("result-text");
    const probBar = document.getElementById("prob-bar");
    if (resultTextEl && probBar) {
      const prob = probBar.getAttribute("aria-valuenow") || "0";
      const entry = {
        result: resultTextEl.textContent.trim(),
        prob: parseFloat(prob).toFixed(1),
        time: new Date().toLocaleString(),
      };
      addHistory(entry);
    }
    renderHistory();
    if(clearBtn){
      clearBtn.addEventListener('click', ()=>{
        localStorage.removeItem('demo_history');
        renderHistory();
      });
    }
    // Re-enable button in case of SPA navigation
    btn.disabled = false;
    btnText.textContent = "Predict";
    spinner.style.display = "none";
  });
})();
