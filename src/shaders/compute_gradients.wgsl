struct GradientParams {
    num_samples: u32,
    loss_type: u32,
    param1: f32,
    param2: f32,
};

@group(0) @binding(0) var<uniform> params: GradientParams;
@group(0) @binding(1) var<storage, read> y_true: array<f32>;
@group(0) @binding(2) var<storage, read> y_pred: array<f32>;
@group(0) @binding(3) var<storage, read_write> gradients: array<f32>;
@group(0) @binding(4) var<storage, read_write> hessians: array<f32>;

// Numerically stable sigmoid function
fn sigmoid(z: f32) -> f32 {
    if (z >= 0.0) {
        return 1.0 / (1.0 + exp(-z));
    } else {
        let ez = exp(z);
        return ez / (1.0 + ez);
    }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= params.num_samples) {
        return;
    }

    let yt = y_true[idx];
    let yp = y_pred[idx];
    var g: f32 = 0.0;
    var h: f32 = 1.0;

    switch (params.loss_type) {
        case 0u: { // RMSE: L = 0.5 * (yp - yt)^2 -> g = yp - yt, h = 1.0
            g = yp - yt;
            h = 1.0;
        }
        case 1u: { // Logloss: g = p - yt, h = p(1-p)
            let p = sigmoid(yp);
            g = p - yt;
            h = max(p * (1.0 - p), 1.0e-16);
        }
        case 2u: { // MAE: L = |yp - yt|
            let diff = yp - yt;
            if (diff > 0.0) {
                g = 1.0;
            } else if (diff < 0.0) {
                g = -1.0;
            } else {
                g = 0.0;
            }
            h = 1.0;
        }
        case 3u: { // CrossEntropy: soft labels, yt clamped to [0, 1]
            let p = sigmoid(yp);
            g = p - clamp(yt, 0.0, 1.0);
            h = max(p * (1.0 - p), 1.0e-16);
        }
        case 4u: { // Huber: g = diff (|diff| <= delta), else delta * sign(diff); h = 1.0
            var delta: f32 = 1.0;
            if (params.param1 > 0.0) {
                delta = params.param1;
            }
            let diff = yp - yt;
            if (abs(diff) <= delta) {
                g = diff;
            } else if (diff > 0.0) {
                g = delta;
            } else {
                g = -delta;
            }
            h = 1.0;
        }
        case 5u: { // MAPE: g = sign(yp - yt) / max(|yt|, 1e-6), h = 1 / max(|yt|, 1e-6)
            let denom = max(abs(yt), 1.0e-6);
            let mape_diff = yp - yt;
            if (mape_diff > 0.0) {
                g = 1.0 / denom;
            } else if (mape_diff < 0.0) {
                g = -1.0 / denom;
            } else {
                g = 0.0;
            }
            h = 1.0 / denom;
        }
        case 6u: { // MultiClass (scalar fallback): binary logit, same as Logloss
            let p = sigmoid(yp);
            g = p - yt;
            h = max(p * (1.0 - p), 1.0e-16);
        }
        default: {
            g = yp - yt;
            h = 1.0;
        }
    }

    gradients[idx] = g;
    hessians[idx] = h;
}
