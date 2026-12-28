#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <unitree_hg/msg/low_state.hpp>
#include <urdf/model.h>

#include "motor_crc_hg.h"

using namespace std::chrono_literals;
using State = unitree_hg::msg::LowState;
using Target = sensor_msgs::msg::JointState;
using Clock = std::chrono::steady_clock;
using Flag = std_msgs::msg::Bool;
using Status = std_msgs::msg::String;
using Command = unitree_hg::msg::LowCmd;

class ArmBridge : public rclcpp::Node {
    static constexpr int count = 14;
    std::vector<std::string> names;
    std::vector<double> kp, kd, torque_cap;
    std::array<double, count> lower{}, upper{}, q{}, goal{}, gravity{}, feed{};
    double speed{}, tracking{}, weight = 0;
    int raw_limit = 0;
    bool active = false, fault = false, releasing = false;
    State::SharedPtr state;
    Clock::time_point received{}, heartbeat{}, updated{}, last_tick{}, palms_time{};
    rclcpp::Publisher<Command>::SharedPtr output;
    rclcpp::Publisher<Status>::SharedPtr status;
    rclcpp::Subscription<State>::SharedPtr states;
    rclcpp::Subscription<Target>::SharedPtr targets;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr palms;
    rclcpp::Subscription<Flag>::SharedPtr permit, stop, release;
    rclcpp::TimerBase::SharedPtr timer, reporter;

public:
    /**
     * Вход: параметры ROS 2 с проверенными пределами и коэффициентами приводов.
     * Выход: экземпляр ArmBridge.
     * Описание функции: включает парный поток только при явном разрешении.
     */
    ArmBridge() : Node("box_arms") {
        if (!declare_parameter("enable_hardware", false))
            throw std::runtime_error("Hardware disabled");
        kp = gains("kp");
        kd = gains("kd");
        torque_cap = gains("torque_limit_nm");
        speed = declare_parameter("speed_rad_s", 0.0);
        tracking = declare_parameter("tracking_rad", 0.0);
        raw_limit = declare_parameter("raw_cell_limit", 0);
        if (raw_limit <= 0 || raw_limit > 65535)
            throw std::runtime_error("Set raw_cell_limit");
        if (!(speed > 0 && speed <= 1 && tracking > 0 && tracking <= 0.2))
            throw std::runtime_error("Set speed_rad_s and tracking_rad");
        load_limits();
        output = create_publisher<Command>("/arm_sdk", 1);
        status = create_publisher<Status>("/box/arm_status", 1);
        states = create_subscription<State>("/lowstate", rclcpp::SensorDataQoS().keep_last(1),
                                            std::bind(&ArmBridge::read, this, std::placeholders::_1));
        targets = create_subscription<Target>("/box/targets", 1,
                                              std::bind(&ArmBridge::accept, this, std::placeholders::_1));
        palms = create_subscription<sensor_msgs::msg::Image>("/box/touch", 1,
                      std::bind(&ArmBridge::touch, this, std::placeholders::_1));
        permit = create_subscription<Flag>("/box/deadman", 1,
                                           std::bind(&ArmBridge::allow, this, std::placeholders::_1));
        stop = create_subscription<Flag>("/box/stop", 1,
                                         std::bind(&ArmBridge::halt, this, std::placeholders::_1));
        release = create_subscription<Flag>("/box/handover", 1,
                                            std::bind(&ArmBridge::handover, this, std::placeholders::_1));
        timer = create_wall_timer(2ms, std::bind(&ArmBridge::tick, this));
        reporter = create_wall_timer(40ms, std::bind(&ArmBridge::report, this));
    }

private:
    /**
     * Вход: name (string) — параметр семи суставов одной руки.
     * Выход: vector<double> — положительные значения в порядке SDK.
     * Описание функции: отклоняет неполную аппаратную конфигурацию.
     */
    std::vector<double> gains(const std::string &name) {
        auto values = declare_parameter<std::vector<double>>(name, std::vector<double>{});
        if (values.size() != 7) throw std::runtime_error(name);
        for (double v : values)
            if (!std::isfinite(v) || v <= 0) throw std::runtime_error(name);
        return values;
    }

    /**
     * Вход: нет параметров.
     * Выход: void.
     * Описание функции: читает пределы суставов из той же URDF, что и MoveIt.
     */
    void load_limits() {
        urdf::Model model;
        auto folder = ament_index_cpp::get_package_share_directory("g1_robot_description");
        if (!model.initFile(folder + "/urdf/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf"))
            throw std::runtime_error("G1 model unavailable");
        for (std::string side : {"left", "right"}) {
            for (std::string part : {"shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                                     "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"}) {
                const auto i = names.size();
                names.push_back(side + "_" + part + "_joint");
                auto joint = model.getJoint(names.back());
                if (!joint || !joint->limits) throw std::runtime_error(names.back());
                lower[i] = joint->limits->lower;
                upper[i] = joint->limits->upper;
                if (speed > joint->limits->velocity || torque_cap[i % 7] > joint->limits->effort)
                    throw std::runtime_error("Above URDF limits: " + names.back());
            }
        }
    }

    /**
     * Вход: msg (State) — актуальные положения и моменты G1.
     * Выход: void.
     * Описание функции: контролирует отклонение и перегрузку независимо от зрения.
     */
    void read(State::SharedPtr msg) {
        if (state && state->tick == msg->tick) return;
        state = msg;
        received = Clock::now();
        for (int i = 0; i < count; ++i) {
            const auto &m = state->motor_state[15 + i];
            if (!std::isfinite(m.q) || !std::isfinite(m.dq) || !std::isfinite(m.tau_est) ||
                std::abs(m.tau_est) >= torque_cap[i % 7] ||
                (active && std::abs(q[i] - m.q) > tracking)) fault = true;
        }
    }

    /**
     * Вход: msg (Image) — сырые отсчёты с ладоней и пальцев.
     * Выход: void.
     * Описание функции: отслеживает абсолютный пик даже между кадрами камеры.
     */
    void touch(const sensor_msgs::msg::Image &msg) {
        const auto age = (now() - rclcpp::Time(msg.header.stamp)).seconds();
        if (age < 0 || age > 0.12 || msg.data.size() != 4248 || msg.width != 1062 || msg.height != 2 ||
            msg.encoding != "16UC1" || msg.is_bigendian) {
            fault = true;
            return;
        }
        for (size_t i = 0; i < msg.data.size(); i += 2) {
            int raw = msg.data[i] + 256 * msg.data[i + 1];
            if (raw >= raw_limit) fault = true;
        }
        palms_time = Clock::now();
    }

    /**
     * Вход: msg (Bool) — периодическое внешнее разрешение оператора.
     * Выход: void.
     * Описание функции: фиксирует отпускание кнопки при активном управлении.
     */
    void allow(const Flag &msg) {
        if (!msg.data && active) fault = true;
        heartbeat = msg.data ? Clock::now() : Clock::time_point{};
    }

    /**
     * Вход: msg (Bool) — команда блокировки.
     * Выход: void.
     * Описание функции: запрещает новые цели до перезапуска узла.
     */
    void halt(const Flag &msg) {
        if (msg.data) fault = true;
    }

    /**
     * Вход: msg (Bool) — подтверждение оператора после разгрузки рук.
     * Выход: void.
     * Описание функции: плавно возвращает управление штатному контроллеру.
     */
    void handover(const Flag &msg) {
        if (active && msg.data) releasing = true;
    }

    /**
     * Вход: msg (JointState) — 14 углов в рад и компенсация тяжести в Н·м.
     * Выход: void.
     * Описание функции: принимает только полную свежую пару целей.
     */
    void accept(const Target &msg) {
        if (fault || releasing || !state) return;
        auto t = Clock::now();
        double age = (now() - rclcpp::Time(msg.header.stamp)).seconds();
        if (t - received > 60ms || t - palms_time > 120ms || t - heartbeat > 200ms ||
            age < 0 || age > 0.12 ||
            msg.name != names || msg.position.size() != count || msg.effort.size() != count ||
            count_publishers("/arm_sdk") != 1 || count_publishers("/box/targets") != 1) {
            fault = true;
            return;
        }
        for (int i = 0; i < count; ++i) {
            if (!active) q[i] = state->motor_state[15 + i].q;
            auto value = msg.position[i];
            if (!std::isfinite(value) || !std::isfinite(msg.effort[i]) ||
                value < lower[i] || value > upper[i] ||
                std::abs(value - q[i]) > (active ? tracking : 0.02) ||
                std::abs(msg.effort[i]) >= torque_cap[i % 7]) {
                fault = true;
                return;
            }
        }
        std::copy(msg.position.begin(), msg.position.end(), goal.begin());
        std::copy(msg.effort.begin(), msg.effort.end(), gravity.begin());
        updated = t;
        active = true;
    }

    /**
     * Вход: нет параметров.
     * Выход: void.
     * Описание функции: публикует состояние блокировки для клиентского контура.
     */
    void report() {
        Status msg;
        msg.data = fault ? "fault" : releasing ? (active ? "handover" : "released") : !active ? "idle" :
                   weight < 1 ? "arming" : "active";
        status->publish(msg);
        // После передачи больше не занимаем /arm_sdk в следующих сеансах.
        if (releasing && !active) rclcpp::shutdown();
    }

    /**
     * Вход: нет параметров.
     * Выход: void.
     * Описание функции: ограничивает скорость и держит последнюю уставку при отказе.
     */
    void tick() {
        if (!active) return;
        auto t = Clock::now();
        double dt = std::min(0.002, std::chrono::duration<double>(t - last_tick).count());
        last_tick = t;
        if (!releasing && (t - received > 60ms || t - palms_time > 120ms ||
            t - heartbeat > 200ms || t - updated > 250ms))
            fault = true;
        if (releasing) weight = std::max(0., weight - dt);
        else if (!fault) weight = std::min(1., weight + dt);

        Command cmd;
        cmd.mode_machine = state->mode_machine;
        cmd.mode_pr = 0;
        cmd.motor_cmd[29].mode = 1;
        cmd.motor_cmd[29].q = weight;
        for (int i = 0; i < count; ++i) {
            if (!fault && !releasing) {
                q[i] += std::clamp(goal[i] - q[i], -speed * dt, speed * dt);
                feed[i] = gravity[i];
            }
            auto &m = cmd.motor_cmd[15 + i];
            m.mode = 1;
            m.q = q[i];
            m.kp = kp[i % 7];
            m.kd = kd[i % 7];
            const auto &actual = state->motor_state[15 + i];
            double cap = torque_cap[i % 7];
            double pd = m.kp * (q[i] - actual.q) - m.kd * actual.dq;
            m.tau = std::isfinite(pd) ?
                std::clamp(std::clamp(pd + feed[i], -cap, cap) - pd, -cap, cap) : 0.;
        }
        get_crc(cmd);
        output->publish(cmd);
        if (releasing && weight == 0.) active = false;
    }
};

/**
 * Вход: argc (int), argv (char**) — параметры ROS.
 * Выход: int — код завершения.
 * Описание функции: запускает единственный последовательный обработчик привода.
 */
int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<ArmBridge>());
    rclcpp::shutdown();
    return 0;
}
