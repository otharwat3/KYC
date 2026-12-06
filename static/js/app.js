let activeStream = null;
let poseInterval = null;
let poseBusy = false;

let stage = 'idle';
let baseYaw = null;
let firstDirection = 0;
let centerTicks = 0;
let capturedFrames = [];
let capturedYaws = [];
let uploadedSelfieVideo = null;

let frontIdB64 = null;
let backIdB64 = null;
let latestAuditReport = null;
let yawChartInstance = null;

document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('nav-verify').addEventListener('click', () => switchTab('verify'));
    document.getElementById('nav-review').addEventListener('click', () => switchTab('review'));

    const slider = document.getElementById('threshold-slider');
    slider.addEventListener('input', () => {
        document.getElementById('threshold-label').innerText = `${Math.round(slider.value * 100)}%`;
    });

    document.getElementById('btn-start-verify').addEventListener('click', startLivenessScreen);
    document.getElementById('btn-cancel-live').addEventListener('click', resetWizard);
    document.getElementById('btn-cancel-front').addEventListener('click', resetWizard);
    document.getElementById('btn-cancel-back').addEventListener('click', resetWizard);
    document.getElementById('btn-restart').addEventListener('click', resetWizard);

    document.getElementById('fallback-video-file').addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) {
            stopMedia();
            uploadedSelfieVideo = e.target.files[0];
            showScreen('screen-front', 2);
        }
    });

    document.getElementById('btn-cam-front').addEventListener('click', () => toggleIdCamera('front'));
    document.getElementById('btn-cam-back').addEventListener('click', () => toggleIdCamera('back'));
    document.getElementById('file-front').addEventListener('change', (e) => handleIdFileSelect('front', e.target));
    document.getElementById('file-back').addEventListener('change', (e) => handleIdFileSelect('back', e.target));

    document.getElementById('btn-to-back').addEventListener('click', () => {
        stopMedia();
        showScreen('screen-back', 3);
    });

    document.getElementById('btn-submit-verify').addEventListener('click', submitFullVerification);
    document.getElementById('btn-download-json').addEventListener('click', downloadAuditJson);
});

function stopMedia() {
    if (poseInterval) {
        clearInterval(poseInterval);
        poseInterval = null;
    }
    if (activeStream) {
        activeStream.getTracks().forEach((track) => track.stop());
        activeStream = null;
    }
}

function setStepper(stepNum) {
    const stepper = document.getElementById('wizard-stepper');
    if (stepNum === 0) {
        stepper.classList.add('hidden');
        return;
    }
    stepper.classList.remove('hidden');
    for (let i = 1; i <= 4; i++) {
        const el = document.getElementById(`step-ind-${i}`);
        const circle = el.querySelector('.step-circle');
        el.classList.remove('step-active', 'step-done');
        if (i < stepNum) {
            el.classList.add('step-done');
            circle.innerText = '✓';
        } else if (i === stepNum) {
            el.classList.add('step-active');
            circle.innerText = String(i);
        } else {
            circle.innerText = String(i);
        }
    }
}

function showScreen(screenId, stepNum = 0) {
    ['screen-start', 'screen-liveness', 'screen-front', 'screen-back', 'screen-loading', 'screen-results'].forEach((id) => {
        document.getElementById(id).classList.add('hidden');
    });
    document.getElementById(screenId).classList.remove('hidden');
    setStepper(stepNum);
}

function switchTab(tab) {
    stopMedia();
    ['verify', 'review'].forEach((t) => {
        document.getElementById(`tab-${t}`).classList.add('hidden');
        document.getElementById(`nav-${t}`).classList.remove('nav-btn-active');
    });
    document.getElementById(`tab-${tab}`).classList.remove('hidden');
    document.getElementById(`nav-${tab}`).classList.add('nav-btn-active');
    if (tab === 'review') fetchReviews();
}

function resetWizard() {
    stopMedia();
    stage = 'idle';
    baseYaw = null;
    firstDirection = 0;
    centerTicks = 0;
    capturedFrames = [];
    capturedYaws = [];
    uploadedSelfieVideo = null;
    frontIdB64 = null;
    backIdB64 = null;

    document.getElementById('btn-to-back').disabled = true;
    ['front', 'back'].forEach((side) => {
        document.getElementById(`${side}-video`).classList.add('hidden');
        document.getElementById(`${side}-guide`).classList.add('hidden');
        document.getElementById(`${side}-img-preview`).classList.add('hidden');
        document.getElementById(`${side}-empty-state`).classList.remove('hidden');
        document.getElementById(`btn-cam-${side}`).innerText = 'Open Camera';
    });

    showScreen('screen-start', 0);
}

function snapFrame(videoEl) {
    const canvas = document.getElementById('frame-grabber');
    canvas.width = videoEl.videoWidth || 640;
    canvas.height = videoEl.videoHeight || 480;
    canvas.getContext('2d').drawImage(videoEl, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.9);
}

async function startLivenessScreen() {
    resetWizard();
    showScreen('screen-liveness', 1);

    const videoEl = document.getElementById('liveness-video');
    const bannerMsg = document.getElementById('live-banner-msg');
    const hintEl = document.getElementById('live-hint');
    const ovalEl = document.getElementById('oval-ring');

    try {
        activeStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'user', width: 640, height: 480 },
            audio: false,
        });
        videoEl.srcObject = activeStream;
        stage = 'center';
        updatePosePills(1);
        bannerMsg.innerText = 'Step 1/3: Look straight at the camera';
        hintEl.innerText = 'Hold your face centered inside the oval frame...';

        poseInterval = setInterval(async () => {
            if (poseBusy || stage === 'done' || videoEl.readyState < 2) return;
            poseBusy = true;
            try {
                const frameB64 = snapFrame(videoEl);
                const res = await fetch('/api/check-pose', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ image_b64: frameB64 }),
                });
                const data = await res.json();

                if (data.face_count === 0) {
                    ovalEl.style.borderColor = '#f59e0b';
                    hintEl.innerText = 'No face detected — move closer to the oval frame';
                    return;
                }
                if (data.face_count > 1) {
                    ovalEl.style.borderColor = '#ef4444';
                    hintEl.innerText = 'Multiple faces detected — ensure only you are in frame';
                    return;
                }

                ovalEl.style.borderColor = '#10b981';
                const yaw = data.yaw;
                document.getElementById('live-yaw-badge').innerText = `Yaw: ${yaw}°`;

                if (stage === 'center') {
                    if (Math.abs(yaw) <= 12) {
                        centerTicks++;
                        hintEl.innerText = 'Great, hold steady for a moment...';
                        if (centerTicks >= 2) {
                            baseYaw = yaw;
                            capturedFrames.push(frameB64);
                            capturedYaws.push(yaw);
                            stage = 'turn1';
                            updatePosePills(2);
                            bannerMsg.innerText = 'Step 2/3: Turn your head to the RIGHT';
                            hintEl.innerText = 'Waiting for right head rotation...';
                        }
                    } else {
                        centerTicks = 0;
                        hintEl.innerText = 'Align your face straight toward the camera';
                    }
                } else if (stage === 'turn1') {
                    const delta = yaw - baseYaw;
                    if (Math.abs(delta) >= 14) {
                        firstDirection = Math.sign(delta);
                        capturedFrames.push(frameB64);
                        capturedYaws.push(yaw);
                        stage = 'turn2';
                        updatePosePills(3);
                        bannerMsg.innerText = 'Step 3/3: Now turn your head to the LEFT';
                        hintEl.innerText = 'Waiting for opposite head rotation...';
                    }
                } else if (stage === 'turn2') {
                    const delta = yaw - baseYaw;
                    if (Math.sign(delta) === -firstDirection && Math.abs(delta) >= 14) {
                        capturedFrames.push(frameB64);
                        capturedYaws.push(yaw);
                        stage = 'done';
                        bannerMsg.innerText = 'Liveness Check Complete!';
                        hintEl.innerText = 'Proceeding to Front ID capture...';
                        stopMedia();
                        setTimeout(() => showScreen('screen-front', 2), 600);
                    }
                }
            } finally {
                poseBusy = false;
            }
        }, 380);
    } catch (err) {
        alert(`Unable to access webcam: ${err.message}`);
        resetWizard();
    }
}

function updatePosePills(activeNum) {
    for (let i = 1; i <= 3; i++) {
        const pill = document.getElementById(`pose-pill-${i}`);
        pill.classList.remove('pose-pill-active', 'pose-pill-done');
        if (i < activeNum) pill.classList.add('pose-pill-done');
        else if (i === activeNum) pill.classList.add('pose-pill-active');
    }
}

async function toggleIdCamera(side) {
    const videoEl = document.getElementById(`${side}-video`);
    const guideEl = document.getElementById(`${side}-guide`);
    const previewEl = document.getElementById(`${side}-img-preview`);
    const emptyEl = document.getElementById(`${side}-empty-state`);
    const btn = document.getElementById(`btn-cam-${side}`);

    if (activeStream) {
        const b64 = snapFrame(videoEl);
        stopMedia();
        videoEl.classList.add('hidden');
        guideEl.classList.add('hidden');
        previewEl.src = b64;
        previewEl.classList.remove('hidden');
        btn.innerText = 'Retake Photo';

        if (side === 'front') {
            frontIdB64 = b64;
            document.getElementById('btn-to-back').disabled = false;
        } else {
            backIdB64 = b64;
        }
        return;
    }

    try {
        activeStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'environment', width: 1920, height: 1080 },
            audio: false,
        });
        videoEl.srcObject = activeStream;
        videoEl.classList.remove('hidden');
        guideEl.classList.remove('hidden');
        previewEl.classList.add('hidden');
        emptyEl.classList.add('hidden');
        btn.innerText = 'Capture Photo';
    } catch (err) {
        alert(`Camera unavailable: ${err.message}`);
    }
}

function handleIdFileSelect(side, input) {
    if (!input.files || !input.files[0]) return;
    stopMedia();
    const reader = new FileReader();
    reader.onload = (e) => {
        const b64 = e.target.result;
        document.getElementById(`${side}-video`).classList.add('hidden');
        document.getElementById(`${side}-guide`).classList.add('hidden');
        document.getElementById(`${side}-empty-state`).classList.add('hidden');
        const previewEl = document.getElementById(`${side}-img-preview`);
        previewEl.src = b64;
        previewEl.classList.remove('hidden');

        if (side === 'front') {
            frontIdB64 = b64;
            document.getElementById('btn-to-back').disabled = false;
        } else {
            backIdB64 = b64;
        }
    };
    reader.readAsDataURL(input.files[0]);
}

async function submitFullVerification() {
    stopMedia();
    showScreen('screen-loading', 4);
    const threshold = parseFloat(document.getElementById('threshold-slider').value);

    try {
        let res;
        if (uploadedSelfieVideo) {
            const fd = new FormData();
            fd.append('threshold', threshold);
            fd.append('id_front_b64', frontIdB64);
            fd.append('id_back_b64', backIdB64 || '');
            fd.append('video_file', uploadedSelfieVideo);
            res = await fetch('/api/verify-uploaded-video', { method: 'POST', body: fd });
        } else {
            res = await fetch('/api/verify-live', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    frames_b64: capturedFrames,
                    yaws: capturedYaws,
                    id_front_b64: frontIdB64,
                    id_back_b64: backIdB64,
                    threshold: threshold,
                }),
            });
        }

        const data = await res.json();
        if (!res.ok) {
            alert(data.error || 'Verification failed.');
            resetWizard();
            return;
        }
        latestAuditReport = data;
        renderFinalReport(data);
        fetchReviews();
    } catch (err) {
        alert(`Server connection error: ${err.message}`);
        resetWizard();
    }
}

function renderFinalReport(data) {
    showScreen('screen-results', 4);

    const banner = document.getElementById('res-banner');
    banner.className = 'decision-banner ';
    if (data.decision === 'VERIFIED') {
        banner.className += 'bg-emerald-50 border-emerald-200 text-emerald-950';
    } else if (data.decision === 'HUMAN_REVIEW') {
        banner.className += 'bg-amber-50 border-amber-200 text-amber-950';
    } else {
        banner.className += 'bg-rose-50 border-rose-200 text-rose-950';
    }

    document.getElementById('res-case-id').innerText = data.case_id || 'N/A';
    document.getElementById('res-title').innerText = data.decision_title;
    document.getElementById('res-reason').innerText = data.decision_reason;

    // 1. OCR
    document.getElementById('res-ocr-conf').innerText = `${data.ocr.avg_confidence}% Avg`;
    document.getElementById('res-ocr-lines').innerHTML = (data.ocr.lines || [])
        .map(
            (l) => `
        <div class="flex items-center justify-between gap-2 text-xs p-2 rounded-xl border ${
            l.status === 'error'
                ? 'bg-rose-50 border-rose-200 text-rose-800'
                : l.status === 'warning'
                ? 'bg-amber-50 border-amber-200 text-amber-800'
                : 'bg-slate-50 border-slate-200/80 text-slate-800'
        }">
            <span class="text-[10px] font-mono opacity-60 shrink-0">[${l.side}]</span>
            <span dir="auto" class="font-semibold flex-1 text-right">${l.text}</span>
            <span class="font-mono text-[11px] shrink-0">${l.confidence}%</span>
        </div>
    `
        )
        .join('');

    // 2. Data Consistency
    const val = data.data_validation || {
        is_consistent: true,
        status_label: 'CONSISTENT',
        errors: [],
        warnings: [],
        dates_detected: [],
    };
    const valBadge = document.getElementById('res-val-badge');
    valBadge.innerText = val.status_label;
    valBadge.className = `metric-pill ${
        val.is_consistent ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-800'
    }`;
    document.getElementById('res-dates').innerText = val.dates_detected.length
        ? val.dates_detected.join(', ')
        : 'None';

    const issues = [...(val.errors || []), ...(val.warnings || [])];
    document.getElementById('res-val-issues').innerHTML = issues.length
        ? issues.map((i) => `<li class="text-rose-700">${i}</li>`).join('')
        : '<li class="text-emerald-700">All schema and calendar date rules passed.</li>';

    // 3. Face Match
    const fm = data.face_match || {};
    const faceBadge = document.getElementById('res-face-badge');
    if (fm.detected) {
        document.getElementById('res-id-crop').src = fm.id_face_b64;
        document.getElementById('res-selfie-crop').src = fm.selfie_face_b64;
        document.getElementById('res-sim-pct').innerText = `${fm.similarity_pct}%`;
        document.getElementById('res-sim-thresh').innerText = `Min ${fm.threshold_pct}%`;
        const passed = fm.similarity_pct >= fm.threshold_pct;
        faceBadge.innerText = passed ? 'MATCH' : 'BELOW MIN';
        faceBadge.className = `metric-pill ${
            passed ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'
        }`;
    } else {
        document.getElementById('res-sim-pct').innerText = '0%';
        faceBadge.innerText = 'NO FACE';
        faceBadge.className = 'metric-pill bg-rose-100 text-rose-800';
    }

    // 4. Liveness
    const lv = data.liveness || { is_live: false, yaw_range: 0, max_left: 0, max_right: 0, trajectory: [] };
    const liveBadge = document.getElementById('res-live-badge');
    liveBadge.innerText = lv.is_live ? 'LIVE HUMAN' : 'FAILED';
    liveBadge.className = `metric-pill ${
        lv.is_live ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-800'
    }`;
    document.getElementById('res-yaw-left').innerText = `${lv.max_left ?? 0}°`;
    document.getElementById('res-yaw-range').innerText = `${lv.yaw_range ?? 0}°`;
    document.getElementById('res-yaw-right').innerText = `+${lv.max_right ?? 0}°`;

    renderYawChart(lv.trajectory || []);
}

function renderYawChart(trajectory) {
    try {
        if (typeof Chart === 'undefined') return;
        const ctx = document.getElementById('yawChart').getContext('2d');
        if (yawChartInstance) yawChartInstance.destroy();
        yawChartInstance = new Chart(ctx, {
            type: 'line',
            data: {
                labels: trajectory.map((p) => p.time),
                datasets: [
                    {
                        label: 'Head Yaw (°)',
                        data: trajectory.map((p) => p.yaw),
                        borderColor: '#10b981',
                        backgroundColor: 'rgba(16, 185, 129, 0.14)',
                        borderWidth: 2,
                        tension: 0.35,
                        fill: true,
                        pointRadius: 3,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: { x: { display: false }, y: { ticks: { font: { size: 9 } } } },
            },
        });
    } catch (_) {
        // Ignore chart errors offline
    }
}

async function fetchReviews() {
    const res = await fetch('/api/reviews');
    const data = await res.json();
    const reviews = data.reviews || [];
    document.getElementById('review-badge').innerText = reviews.filter((r) => r.status === 'PENDING').length;

    const container = document.getElementById('review-queue-list');
    if (!reviews.length) {
        container.innerHTML =
            '<div class="surface-card p-8 text-center text-sm text-slate-500">No pending cases in the compliance queue.</div>';
        return;
    }
    container.innerHTML = reviews
        .map(
            (item) => `
        <div class="surface-card p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div class="flex items-center gap-3">
                <img src="${item.id_face_b64}" alt="ID" class="w-14 h-14 rounded-xl object-cover border" />
                <img src="${item.selfie_face_b64}" alt="Selfie" class="w-14 h-14 rounded-xl object-cover border" />
                <div>
                    <div class="text-xs font-mono font-bold">${item.case_id} • <span class="text-amber-600">${item.status}</span></div>
                    <div class="text-xs text-rose-700 mt-0.5">${item.reasons.join(' | ')}</div>
                </div>
            </div>
            <div class="flex gap-2 shrink-0">
                <button onclick="decideReview('${item.case_id}', 'APPROVED')" class="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-bold">Approve</button>
                <button onclick="decideReview('${item.case_id}', 'REJECTED')" class="px-4 py-2 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-xs font-bold">Reject</button>
            </div>
        </div>
    `
        )
        .join('');
}

async function decideReview(caseId, decision) {
    await fetch(`/api/reviews/${caseId}/decide`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ decision }),
    });
    fetchReviews();
}

function downloadAuditJson() {
    if (!latestAuditReport) return;
    const copy = JSON.parse(JSON.stringify(latestAuditReport));
    if (copy.face_match) {
        delete copy.face_match.id_face_b64;
        delete copy.face_match.selfie_face_b64;
    }
    const blob = new Blob([JSON.stringify(copy, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${copy.case_id || 'kyc_audit'}.json`;
    a.click();
}