#include "tasks/detector.hpp"
#include "tools/img_tools.hpp"
#include "fmt/core.h"
#include <cmath>
#include <vector>

// clang-format off
// 相机内参
static const cv::Mat camera_matrix =
    (cv::Mat_<double>(3, 3) <<  3459.981717, 0.000000, 1523.076759, 
                                0.000000, 3469.145301, 1019.198285, 
                                0.000000, 0.000000, 1.000000 );

// 畸变系数
static const cv::Mat distort_coeffs =
    (cv::Mat_<double>(1, 5) << -0.091955, 0.395148, 0.003058, -0.000456, 0.000000 );

// 投影矩阵
static const cv::Mat projection_matrix =
    (cv::Mat_<double>(3, 4) << 3483.396240, 0.000000, 1522.190508, 0.000000,
                                0.000000, 3486.235840, 1023.456894, 0.000000,
                                0.000000, 0.000000, 1.000000, 0.000000 );

static const double LIGHTBAR_LENGTH = 0.056; // 灯条长度    单位：米
static const double ARMOR_WIDTH = 0.135;     // 装甲板宽度  单位：米

// 物体坐标系下四个点的坐标
static const std::vector<cv::Point3f> object_points {
    { -ARMOR_WIDTH / 2, -LIGHTBAR_LENGTH / 2, 0 },  
    { ARMOR_WIDTH / 2, -LIGHTBAR_LENGTH / 2, 0 },   
    { ARMOR_WIDTH / 2, LIGHTBAR_LENGTH / 2, 0 },    
    { -ARMOR_WIDTH / 2, LIGHTBAR_LENGTH / 2, 0 }    
};

// 弹道解算参数
static const double GRAVITY = 9.81;  // 重力加速度 (m/s^2)
static const double AIR_RESISTANCE_COEFF = 0.47; // 阻力系数，基于球形物体（需要根据实验调整）
static const double AIR_DENSITY = 1.225; // 空气密度 (kg/m³)
static const double BULLET_RADIUS = 0.02; // 弹丸半径 (米)
static const double BULLET_MASS = 0.005; // 弹丸质量 (kg)

// 数值积分的时间步长
static const double DT = 0.01; // 时间步长 (秒)

// 计算弹丸的飞行轨迹（考虑空气阻力、风速等因素）
void calculate_trajectory(double target_distance, double speed, double wind_speed, double& yaw, double& pitch)
{
    // 初始化变量
    double angle = 45.0;  // 发射角度（度）
    double angle_rad = angle * CV_PI / 180.0;  // 转换为弧度

    double v_x = speed * cos(angle_rad);  // 水平分量
    double v_y = speed * sin(angle_rad);  // 垂直分量
    double x = 0, y = 0;  // 弹丸初始位置

    // 风速对水平分量的影响
    double wind_effect = wind_speed;

    // 计算空气阻力影响下的弹丸轨迹
    while (y >= 0) {
        // 计算空气阻力
        double v = sqrt(v_x * v_x + v_y * v_y);  // 速度大小
        double drag = 0.5 * AIR_RESISTANCE_COEFF * AIR_DENSITY * M_PI * BULLET_RADIUS * BULLET_RADIUS * v * v;
        double drag_x = drag * (v_x / v);  // 水平方向的阻力
        double drag_y = drag * (v_y / v);  // 垂直方向的阻力

        // 更新速度和位置
        v_x -= drag_x * DT / BULLET_MASS;
        v_y -= (drag_y + GRAVITY) * DT / BULLET_MASS;

        x += v_x * DT;
        y += v_y * DT;

        // 如果目标距离已经达到，跳出循环
        if (x >= target_distance) {
            break;
        }
    }

    // 计算需要的 pitch 和 yaw 角度
    pitch = atan2(y, target_distance);  // 发射角度
    yaw = atan2(y, x);  // 计算水平方向的角度
}

int main(int argc, char *argv[])
{
    auto_aim::Detector detector;

    cv::VideoCapture cap("/home/ly/桌面/Major_project/project_final/测试视频2.webm");
    cv::Mat img;

    while (true)
    {
        cap >> img;
        if (img.empty()) // 读取失败 或 视频结尾
            break;

        auto armors = detector.detect(img);

        if (!armors.empty())
        {
            auto armor = armors.front();           // 如果识别到了大于等于一个装甲板，则取出第一个装甲板来处理
            tools::draw_points(img, armor.points); // 绘制装甲板

            // 填写图像中的四个点
            std::vector<cv::Point2f> img_points {
                armor.left.top,
                armor.right.top,
                armor.right.bottom,
                armor.left.bottom
            };

            cv::Mat rvec, tvec;
            // 解算装甲板位姿
            cv::solvePnP(object_points, img_points, camera_matrix, distort_coeffs, rvec, tvec);

            // 绘制 tvec 和 rvec
            tools::draw_text(img, fmt::format("tvec:  x{: .2f} y{: .2f} z{: .2f}", tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2)), cv::Point2f(10, 60), 1.7, cv::Scalar(0, 255, 255), 3);
            tools::draw_text(img, fmt::format("rvec:  x{: .2f} y{: .2f} z{: .2f}", rvec.at<double>(0), rvec.at<double>(1), rvec.at<double>(2)), cv::Point2f(10, 120), 1.7, cv::Scalar(0, 255, 255), 3);

            // 转换旋转向量为旋转矩阵
            cv::Mat rmat;
            cv::Rodrigues(rvec, rmat);

            // 计算欧拉角
            double yaw = atan2(rmat.at<double>(1, 0), rmat.at<double>(0, 0));  // 假设yaw是绕Z轴旋转
            double pitch = atan2(-rmat.at<double>(2, 0), sqrt(rmat.at<double>(0, 0) * rmat.at<double>(0, 0) + rmat.at<double>(1, 0) * rmat.at<double>(1, 0)));  // pitch绕X轴
            double roll = atan2(rmat.at<double>(2, 1), rmat.at<double>(2, 2));  // roll绕Y轴

            tools::draw_text(img, fmt::format("euler angles:  yaw{: .2f} pitch{: .2f} roll{: .2f}", yaw, pitch, roll), cv::Point2f(10, 180), 1.7, cv::Scalar(0, 255, 255), 3);

            // 弹道解算（考虑空气阻力、风速等因素）
            double target_distance = tvec.at<double>(0);  // 取目标的x位置作为距离
            double speed = 29.0;  // 假设弹丸的速度为29 m/s
            double wind_speed = 5.0;  // 假设风速为5 m/s
            double calculated_yaw, calculated_pitch;
            calculate_trajectory(target_distance, speed, wind_speed, calculated_yaw, calculated_pitch);

            tools::draw_text(img, fmt::format("Calculated angles: yaw{: .2f} pitch{: .2f}", calculated_yaw, calculated_pitch), cv::Point2f(10, 240), 1.7, cv::Scalar(0, 255, 255), 3);
        }

        cv::imshow("press q to quit", img);

        if (cv::waitKey(20) == 'q')
            break;
    }

    cv::destroyAllWindows();
    return 0;
}