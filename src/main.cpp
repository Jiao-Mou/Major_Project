#include "tasks/detector.hpp"
#include "tools/img_tools.hpp"
#include "fmt/core.h"
#include <opencv2/opencv.hpp>
#include <cmath>
#include <vector>
#include <optional>
#include <iostream>
#include <stdexcept>
// ---------------- camera intrinsics (you provided) ----------------
static const cv::Mat camera_matrix =
    (cv::Mat_<double>(3, 3) << 3459.981717, 0.0, 1523.076759,
                                0.0, 3469.145301, 1019.198285,
                                0.0, 0.0, 1.0);

static const cv::Mat distort_coeffs =
    (cv::Mat_<double>(1, 5) << -0.091955, 0.395148, 0.003058, -0.000456, 0.0);

// ---------------- physical sizes (meters) ----------------
// Use correct armor sizes (meters). These are typical Robomaster sizes.
// small armor: 55mm x 135mm (height x width)  -> height ~0.055 m, width ~0.135 m
// large armor: 125mm x 230mm  (example; adjust if different in your task)
static const double ARMOR_SMALL_W = 0.135;   // width (m)
static const double ARMOR_SMALL_H = 0.055;   // height (m)

static const double ARMOR_LARGE_W = 0.230;   // width (m) - change if your large armor differs
static const double ARMOR_LARGE_H = 0.125;   // height (m)

// We'll project the 4 corner points in this order (consistent with your img_points construction):
// tl, tr, br, bl  (but your code uses left.top, right.top, right.bottom, left.bottom — keep same order)
static const std::vector<cv::Point3f> object_points_small = {
    {-ARMOR_SMALL_W/2.0, -ARMOR_SMALL_H/2.0, 0.0},
    { ARMOR_SMALL_W/2.0, -ARMOR_SMALL_H/2.0, 0.0},
    { ARMOR_SMALL_W/2.0,  ARMOR_SMALL_H/2.0, 0.0},
    {-ARMOR_SMALL_W/2.0,  ARMOR_SMALL_H/2.0, 0.0}
};

static const std::vector<cv::Point3f> object_points_large = {
    {-ARMOR_LARGE_W/2.0, -ARMOR_LARGE_H/2.0, 0.0},
    { ARMOR_LARGE_W/2.0, -ARMOR_LARGE_H/2.0, 0.0},
    { ARMOR_LARGE_W/2.0,  ARMOR_LARGE_H/2.0, 0.0},
    {-ARMOR_LARGE_W/2.0,  ARMOR_LARGE_H/2.0, 0.0}
};

// ---------------- ballistic constants (realistic-ish) ----------------
static const double G = 9.81;               // gravity m/s^2
static const double RHO = 1.225;            // air density kg/m^3
// typical small projectile values — adjust if you have real bullets' params
static const double BULLET_MASS = 0.0031;   // 3.1 g
static const double BULLET_DIAM = 0.017;    // 17 mm diameter
static const double BULLET_RADIUS = BULLET_DIAM / 2.0;
static const double BULLET_AREA = M_PI * BULLET_RADIUS * BULLET_RADIUS;
static const double DEFAULT_CD = 0.3;       // drag coefficient (approx)

// time step for trajectory integration
static const double DT = 0.002; // 2 ms for good accuracy

// ---------------- helper: compute reprojection RMSE ----------------
double reprojection_error(const std::vector<cv::Point3f>& obj_pts,
                          const std::vector<cv::Point2f>& img_pts,
                          const cv::Mat& rvec, const cv::Mat& tvec,
                          const cv::Mat& camera_matrix, const cv::Mat& dist)
{
    std::vector<cv::Point2f> projected;
    cv::projectPoints(obj_pts, rvec, tvec, camera_matrix, dist, projected);
    double err = 0.0;
    for (size_t i = 0; i < img_pts.size(); ++i) {
        cv::Point2d d = projected[i] - img_pts[i];
        err += d.x*d.x + d.y*d.y;
    }
    return std::sqrt(err / static_cast<double>(img_pts.size()));
}

// ---------------- try solvePnP with given object points, return rvec,tvec and reproj error ----------------
struct PnPResult {
    cv::Mat rvec;
    cv::Mat tvec;
    double reproj;
};
std::optional<PnPResult> solve_pnp_try(const std::vector<cv::Point3f>& obj_pts,
                                       const std::vector<cv::Point2f>& img_pts)
{
    if (obj_pts.size() != img_pts.size() || obj_pts.empty()) return std::nullopt;
    cv::Mat rvec, tvec;
    bool ok = cv::solvePnP(obj_pts, img_pts, camera_matrix, distort_coeffs, rvec, tvec, false, cv::SOLVEPNP_ITERATIVE);
    if (!ok) return std::nullopt;
    double err = reprojection_error(obj_pts, img_pts, rvec, tvec, camera_matrix, distort_coeffs);
    return PnPResult{rvec, tvec, err};
}

// ---------------- convert rotation matrix -> euler angles (ZYX: yaw-pitch-roll) in degrees ----------------
void rotationMatrixToEulerZYX(const cv::Mat &R, double &yaw_deg, double &pitch_deg, double &roll_deg)
{
    // R expected to be 3x3 CV_64F
    double r00 = R.at<double>(0,0);
    double r01 = R.at<double>(0,1);
    double r02 = R.at<double>(0,2);
    double r10 = R.at<double>(1,0);
    double r11 = R.at<double>(1,1);
    double r12 = R.at<double>(1,2);
    double r20 = R.at<double>(2,0);
    double r21 = R.at<double>(2,1);
    double r22 = R.at<double>(2,2);

    // yaw (around Z): psi
    double yaw = std::atan2(r10, r00);
    // pitch (around Y): theta
    double pitch = std::atan2(-r20, std::sqrt(r21*r21 + r22*r22));
    // roll (around X): phi
    double roll = std::atan2(r21, r22);

    yaw_deg = yaw * 180.0 / M_PI;
    pitch_deg = pitch * 180.0 / M_PI;
    roll_deg = roll * 180.0 / M_PI;
}

// ---------------- projectile simulation with drag and wind ----------------
// returns y (vertical) at horizontal traveled distance x_target for a fired speed and angle
// camera frame: we assume projectile fired from origin (0,0); horizontal axis is along forward direction
// wind_x is lateral along forward axis (m/s) positive adds to vx
double simulate_projectile_y_at_range(double speed, double theta_rad, double range_target,
                                       double wind_along, double cd = DEFAULT_CD)
{
    // initial velocity components (vx forward, vy up)
    double vx = speed * std::cos(theta_rad) + wind_along;
    double vy = speed * std::sin(theta_rad);

    double x = 0.0;
    double y = 0.0;
    double mass = BULLET_MASS;
    while (x < range_target && y > -10.0) { // keep running until beyond range or fell far
        double v = std::sqrt(vx*vx + vy*vy);
        if (v < 1e-6) break;
        // drag magnitude
        double drag = 0.5 * cd * RHO * BULLET_AREA * v * v;
        // drag components (opposite velocity vector)
        double ax_drag = -drag * (vx / v) / mass;
        double ay_drag = -drag * (vy / v) / mass;
        // gravity
        double ay = ay_drag - G;
        double ax = ax_drag; // no other horizontal accel
        // integrate (Euler)
        vx += ax * DT;
        vy += ay * DT;
        x += vx * DT;
        y += vy * DT;
    }
    return y;
}

// ---------------- find elevation angle (theta) that hits target at given horizontal distance and vertical offset
// returns optional angle (rad); if no solution, returns nullopt
std::optional<double> solve_elevation_for_target(double range_target, double target_height,
                                                 double speed, double wind_along, double cd = DEFAULT_CD)
{
    // theta in [ -10deg, 60deg ] search
    double lo = -10.0 * M_PI / 180.0;
    double hi = 60.0 * M_PI / 180.0;
    double y_lo = simulate_projectile_y_at_range(speed, lo, range_target, wind_along, cd) - target_height;
    double y_hi = simulate_projectile_y_at_range(speed, hi, range_target, wind_along, cd) - target_height;

    // if signs same: try scan to find bracket
    if (y_lo * y_hi > 0) {
        // scan few samples for sign change
        int steps = 60;
        double found_lo = lo, found_hi = hi;
        bool bracket = false;
        double prev_theta = lo, prev_y = y_lo;
        for (int i = 1; i <= steps; ++i) {
            double t = lo + (hi - lo) * i / static_cast<double>(steps);
            double yv = simulate_projectile_y_at_range(speed, t, range_target, wind_along, cd) - target_height;
            if (prev_y * yv <= 0) {
                found_lo = prev_theta;
                found_hi = t;
                bracket = true;
                break;
            }
            prev_theta = t;
            prev_y = yv;
        }
        if (!bracket) return std::nullopt;
        lo = found_lo;
        hi = found_hi;
        y_lo = simulate_projectile_y_at_range(speed, lo, range_target, wind_along, cd) - target_height;
        y_hi = simulate_projectile_y_at_range(speed, hi, range_target, wind_along, cd) - target_height;
    }

    // bisection
    for (int iter = 0; iter < 40; ++iter) {
        double mid = 0.5 * (lo + hi);
        double y_mid = simulate_projectile_y_at_range(speed, mid, range_target, wind_along, cd) - target_height;
        if (std::abs(y_mid) < 0.002) { // within 2 mm
            return mid;
        }
        double y_lo_val = simulate_projectile_y_at_range(speed, lo, range_target, wind_along, cd) - target_height;
        if (y_lo_val * y_mid <= 0) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return 0.5 * (lo + hi);
}

// ---------------- main ----------------
int main(int argc, char* argv[])
{
    try {
        auto_aim::Detector detector;

        // video path (change as needed)
        std::string video_path = "/home/ly/桌面/Major_project/project_final/video.avi";
        cv::VideoCapture cap(video_path);
        if (!cap.isOpened()) {
            fmt::print("Failed to open video: {}\n", video_path);
            return -1;
        }

        // optional: check ONNX existence early to avoid crashing every frame
        std::string onnx_path = "/home/ly/桌面/Major_project/project_final/tiny_resnet.onnx";
        cv::Mat temp;
        bool onnx_ok = true;
        try {
            cv::dnn::Net testnet = cv::dnn::readNetFromONNX(onnx_path);
            (void)testnet;
        } catch (const cv::Exception &e) {
            fmt::print("Warning: failed to load ONNX model at '{}'. Classifier will throw if used.\n  OpenCV error: {}\n",
                       onnx_path, e.what());
            onnx_ok = false;
        }

        cv::Mat img;
        while (true) {
            cap >> img;
            if (img.empty()) break;

            auto armors = detector.detect(img);
            if (!armors.empty()) {
                auto armor = armors.front();
                // draw points (assumes armor.points exists and tools->draw_points)
                tools::draw_points(img, armor.points);

                // build image points in same order as object_points (left.top, right.top, right.bottom, left.bottom)
                std::vector<cv::Point2f> img_points = {
                    armor.left.top,
                    armor.right.top,
                    armor.right.bottom,
                    armor.left.bottom
                };

                // try small and large armor, pick the one with smaller reprojection error
                auto small_res = solve_pnp_try(object_points_small, img_points);
                auto large_res = solve_pnp_try(object_points_large, img_points);

                std::optional<PnPResult> chosen;
                bool used_large = false;
                if (small_res && large_res) {
                    chosen = (small_res->reproj <= large_res->reproj) ? small_res : large_res;
                    used_large = (large_res->reproj < small_res->reproj);
                } else if (small_res) {
                    chosen = small_res;
                } else if (large_res) {
                    chosen = large_res;
                    used_large = true;
                } else {
                    // cannot solve PnP
                    tools::draw_text(img, "PnP failed", cv::Point2f(10,60), 1.4, cv::Scalar(0,0,255), 2);
                    cv::imshow("press q to quit", img);
                    if (cv::waitKey(1) == 'q') break;
                    continue;
                }

                cv::Mat rvec = chosen->rvec;
                cv::Mat tvec = chosen->tvec;

                // draw tvec and rvec numeric
                tools::draw_text(img, fmt::format("tvec(m): x{:.2f} y{:.2f} z{:.2f}", tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2)), cv::Point2f(10,60), 1.0, cv::Scalar(0,255,255),2);
                tools::draw_text(img, fmt::format("rvec(rad): x{:.3f} y{:.3f} z{:.3f}", rvec.at<double>(0), rvec.at<double>(1), rvec.at<double>(2)), cv::Point2f(10,90), 1.0, cv::Scalar(0,255,255),2);

                // convert rotation vector to matrix
                cv::Mat R;
                cv::Rodrigues(rvec, R);

                double yaw_deg, pitch_deg, roll_deg;
                rotationMatrixToEulerZYX(R, yaw_deg, pitch_deg, roll_deg);
                tools::draw_text(img, fmt::format("euler (deg): yaw{:.2f} pitch{:.2f} roll{:.2f}", yaw_deg, pitch_deg, roll_deg), cv::Point2f(10, 120), 1.0, cv::Scalar(0,255,255),2);

                // target position in camera frame: tvec = [X, Y, Z] (meters)
                double X = tvec.at<double>(0);
                double Y = tvec.at<double>(1);
                double Z = tvec.at<double>(2);

                // Horizontal "ground" distance (in plane forward): we consider forward = Z, lateral = X
                double horiz_dist = std::sqrt(X*X + Z*Z); // meters
                double target_height = -Y; // camera frame: Y is down positive (depends on your camera convention). If Y is up, remove minus.

                // compute yaw (horizontal) relative to camera pointing direction: atan2(X, Z)
                double yaw_rad = std::atan2(X, Z);
                double yaw_out_deg = yaw_rad * 180.0 / M_PI;

                // ballistic solve for pitch: find elevation angle that makes projectile hit (range=horiz_dist, height=target_height)
                double muzzle_speed = 29.0; // m/s (you can vary 28..30)
                double wind_along = 0.0;    // wind component along shot (m/s); positive increases vx
                double cd = DEFAULT_CD;

                auto theta_opt = solve_elevation_for_target(horiz_dist, target_height, muzzle_speed, wind_along, cd);

                if (theta_opt) {
                    double pitch_out_deg = (*theta_opt) * 180.0 / M_PI;
                    tools::draw_text(img, fmt::format("aim angles: yaw{:.2f} pitch{:.2f}", yaw_out_deg, pitch_out_deg), cv::Point2f(10,160), 1.0, cv::Scalar(0,255,0),2);
                } else {
                    tools::draw_text(img, "aim angles: no solution", cv::Point2f(10,160), 1.0, cv::Scalar(0,0,255),2);
                }
            } // end if armors not empty

            cv::imshow("press q to quit", img);
            if (cv::waitKey(1) == 'q') break;
        } // end frame loop

        cv::destroyAllWindows();
        return 0;
    } catch (const std::exception &e) {
        fmt::print("Uncaught exception: {}\n", e.what());
        return -1;
    }
}