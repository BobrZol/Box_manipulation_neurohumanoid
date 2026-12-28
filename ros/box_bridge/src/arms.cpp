#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <sstream>
#include <utility>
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
    bool command_conflict = false;
    // Как в get_state(): возраст самого измерения, включая чтение Modbus.
    static constexpr auto sample_age = 150ms;
    bool waiting_for_target = false;
    int64_t last_touch_stamp = 0;
    rclcpp::Subscription<Command>::SharedPtr monitor;
    bool active = false, fault = false, releasing = false;
    State::SharedPtr state;
    // 12–14 — поясница G1. Снимок штатного удержания до первой команды SDK.
    rclcpp::Subscription<Command>::SharedPtr native_sub;
    Command::ConstSharedPtr native;
    Clock::time_point native_time{};
    std::array<double, 3> waist_min{}, waist_max{}, waist_effort{}, waist_start{};
    Clock::time_point received{}, updated{}, last_tick{}, palms_time{};
    rclcpp::Publisher<Command>::SharedPtr output;
    rclcpp::Publisher<Status>::SharedPtr status;
    rclcpp::Subscription<State>::SharedPtr states;
    rclcpp::Subscription<Target>::SharedPtr targets;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr palms;
    rclcpp::Subscription<Flag>::SharedPtr stop, release;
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
        monitor = create_subscription<Command>("/arm_sdk", rclcpp::SensorDataQoS(),
            std::bind(&ArmBridge::observe_command, this,
                      std::placeholders::_1, std::placeholders::_2));
        status = create_publisher<Status>("/box/arm_status", 1);
        states = create_subscription<State>("/lowstate", rclcpp::SensorDataQoS().keep_last(1),
                                            std::bind(&ArmBridge::read, this, std::placeholders::_1));
        native_sub = create_subscription<Command>(
            "/lowcmd", rclcpp::SensorDataQoS().keep_last(1),
            std::bind(&ArmBridge::remember_native, this, std::placeholders::_1));
        targets = create_subscription<Target>("/box/targets", 1,
                                              std::bind(&ArmBridge::accept, this, std::placeholders::_1));
        palms = create_subscription<sensor_msgs::msg::Image>("/box/touch", 1,
                      std::bind(&ArmBridge::touch, this, std::placeholders::_1));
        stop = create_subscription<Flag>("/box/stop", 1,
                                         std::bind(&ArmBridge::halt, this, std::placeholders::_1));
        release = create_subscription<Flag>("/box/handover", 1,
                                            std::bind(&ArmBridge::handover, this, std::placeholders::_1));
        timer = create_wall_timer(2ms, std::bind(&ArmBridge::tick, this));
        reporter = create_wall_timer(40ms, std::bind(&ArmBridge::report, this));
    }

private:
    unsigned long accepted = 0, published = 0;

    /**
     * Вход: reason (строка) — причина, details — значения и пределы.
     * Выход: void.
     * Описание функции: сохраняет первую причину, не затирая её последующим stop.
     */
    template<class... Args>
    void fail(const char *reason, const Args &...details) {
        if (fault) return;
        fault = true;
        std::ostringstream line;
        (line << ... << details);
        RCLCPP_ERROR(get_logger(),
            "ARM_FAULT reason=%s active=%d weight=%.4f accepted=%lu published=%lu %s",
            reason, int(active), weight, accepted, published, line.str().c_str());
    }

    /**
     * Вход: t (Clock::time_point) — время проверки.
     * Выход: void.
     * Описание функции: проверяет возраст данных независимо от времени ROS.
     */
    void check_feedback(Clock::time_point t) {
        using Ms = std::chrono::duration<double, std::milli>;
        if (t - received > 60ms)
            fail("lowstate_stale", "age_ms=", Ms(t - received).count(), " limit_ms=60");
        if (!last_touch_stamp || t - palms_time >= sample_age)
            waiting_for_target = true;
    }

    /**
     * Вход: Command — пакет SDK, info (MessageInfo) — идентификатор отправителя.
     * Выход: void.
     * Описание функции: прекращает публикацию при первом чужом пакете управления.
     */
    void observe_command(const Command &, const rclcpp::MessageInfo &info) {
        const auto own = output->get_gid();
        const auto &sender = info.get_rmw_message_info().publisher_gid;
        if (!std::equal(own.data, own.data + RMW_GID_STORAGE_SIZE, sender.data)) {
            if (!command_conflict) RCLCPP_ERROR(get_logger(), "Foreign /arm_sdk command");
            command_conflict = true;
            fail("foreign_arm_sdk");
        }
    }

    /**
     * Вход: нет.
     * Выход: bool — в графе есть только свой мост и, возможно, сервис рук.
     * Описание функции: сопоставляет префикс DDS участника с двумя топиками сервиса.
     */
    bool writers_ok() {
        // В Humble с CycloneDDS get_gid() и граф ROS используют разные форматы.
        // Сравниваем два GUID из графа по 12 байтам участника DDS.
        const auto anchors = get_publishers_info_by_topic("/box/arm_status");
        if (anchors.size() != 1 || anchors.front().node_name() != get_name() ||
            anchors.front().node_namespace() != get_namespace()) {
            fail("arm_status_identity", "publishers=", anchors.size());
            return false;
        }
        const auto anchor = anchors.front().endpoint_gid();
        if (std::all_of(anchor.begin(), anchor.begin() + 12, [](auto x) { return x == 0; })) {
            fail("arm_status_empty_gid");
            return false;
        }
        bool found = false;
        int others = 0;
        for (const auto &writer : get_publishers_info_by_topic("/arm_sdk")) {
            const auto &gid = writer.endpoint_gid();
            if (writer.node_name() == get_name() && writer.node_namespace() == get_namespace() &&
                std::equal(anchor.begin(), anchor.begin() + 12, gid.begin())) {
                if (found) {
                    fail("duplicate_arm_writer", "node=", writer.node_name());
                    return false;
                }
                found = true;
                continue;
            }
            if (++others > 1 || writer.node_name() != "_CREATED_BY_BARE_DDS_APP_") {
                fail("arm_sdk_writer", "node=", writer.node_name(), " other_writers=", others,
                     " own_found_so_far=", found);
                return false;
            }
            for (const auto &topic : {"/api/arm/response", "/arm/action/state"}) {
                bool match = false;
                for (const auto &peer : get_publishers_info_by_topic(topic)) {
                    if (std::equal(gid.begin(), gid.begin()+12, peer.endpoint_gid().begin()))
                        match = true;
                }
                if (!match) {
                    fail("arm_service_gid", "no matching DDS participant on ", topic);
                    return false;
                }
            }
        }
        if (!found) fail("arm_sdk_missing_self", "other_writers=", others);
        return found;
    }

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
        const std::array<std::string, 3> waist_names = {
            "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"};
        for (size_t i = 0; i < waist_names.size(); ++i) {
            const auto joint = model.getJoint(waist_names[i]);
            if (!joint || !joint->limits) throw std::runtime_error(waist_names[i]);
            waist_min[i] = joint->limits->lower;
            waist_max[i] = joint->limits->upper;
            waist_effort[i] = joint->limits->effort;
        }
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
     * Вход: msg (LowCmd) — штатная команда G1 до перехвата.
     * Выход: void.
     * Описание функции: после перехвата не копирует собственную обратную связь.
     */
    void remember_native(Command::ConstSharedPtr msg) {
        if (active || fault || releasing) return;
        native = msg;
        native_time = Clock::now();
    }

    /**
     * Вход: t (time_point) — момент первой цели рук.
     * Выход: void. При отсутствии штатного удержания запрещает перехват.
     * Описание функции: проверяет неподвижную поясницу и уставки трёх приводов.
     */
    void prepare_waist(Clock::time_point t) {
        if (!native || t - native_time > 60ms || count_publishers("/lowcmd") != 1)
            return fail("waist_source", "publishers=", count_publishers("/lowcmd"),
                        " age_ms=", std::chrono::duration<double, std::milli>(t-native_time).count());
        for (int i = 0; i < 3; ++i) {
            const auto &m = native->motor_cmd[12 + i];
            const auto &a = state->motor_state[12 + i];
            if (m.mode != 1 || !std::isfinite(m.q) || !std::isfinite(m.dq) ||
                !std::isfinite(m.kp) || !std::isfinite(m.kd) || !std::isfinite(m.tau) ||
                !std::isfinite(a.q) || !std::isfinite(a.dq) ||
                m.kp <= 0 || m.kd <= 0 || std::abs(m.dq) > .02 || std::abs(a.dq) > .1 ||
                m.q < waist_min[i] || m.q > waist_max[i] || std::abs(m.q - a.q) > .04 ||
                std::abs(m.tau) + m.kp * (.04 + std::abs(m.q-a.q)) + m.kd * .1 >= waist_effort[i])
                return fail("waist_hold_invalid", "index=", 12+i, " mode=", int(m.mode),
                            " q=", m.q, " measured=", a.q, " dq=", m.dq, " speed=", a.dq,
                            " kp=", m.kp, " kd=", m.kd, " tau=", m.tau);
            waist_start[i] = a.q;
            RCLCPP_INFO(get_logger(), "WAIST_HOLD index=%d q=%.5f measured=%.5f kp=%.2f kd=%.2f tau=%.3f",
                        12+i, m.q, a.q, m.kp, m.kd, m.tau);
        }
    }

    /**
     * Вход: cmd (LowCmd&) — формируемый пакет SDK.
     * Выход: void.
     * Описание функции: сохраняет штатную статическую уставку без движения по скорости.
     */
    void hold_waist(Command &cmd) const {
        for (int index = 12; index <= 14; ++index) {
            auto &out = cmd.motor_cmd[index];
            out = native->motor_cmd[index];
            out.dq = 0;
            out.reserve = 0;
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
        if (active && !releasing && !fault) {
            for (int i = 0; i < 3; ++i) {
                const auto &m = state->motor_state[12+i];
                if (!std::isfinite(m.q) || !std::isfinite(m.dq) || !std::isfinite(m.tau_est) ||
                    std::abs(m.q-waist_start[i]) > .04 || std::abs(m.tau_est) >= waist_effort[i])
                    fail("waist_feedback", "index=", 12+i, " initial=", waist_start[i],
                         " measured=", m.q, " limit_rad=0.04 tau=", m.tau_est);
            }
        }
        for (int i = 0; i < count; ++i) {
            const auto &m = state->motor_state[15 + i];
            if (!std::isfinite(m.q) || !std::isfinite(m.dq) || !std::isfinite(m.tau_est))
                fail("invalid_state", names[i], " q=", m.q, " dq=", m.dq, " tau=", m.tau_est);
            else if (std::abs(m.tau_est) >= torque_cap[i % 7])
                fail("measured_torque", names[i], " Nm=", m.tau_est, " limit=", torque_cap[i % 7]);
            else if (active && std::abs(q[i] - m.q) > tracking)
                fail("tracking", names[i], " set_rad=", q[i], " actual_rad=", m.q, " limit=", tracking);
        }
    }

    /**
     * Вход: msg (Image) — сырые отсчёты с ладоней и пальцев.
     * Выход: void.
     * Описание функции: отслеживает абсолютный пик даже между кадрами камеры.
     */
    void touch(const sensor_msgs::msg::Image &msg) {
        const auto stamp = rclcpp::Time(msg.header.stamp);
        const auto age = (now() - stamp).seconds();
        if (age < 0 || msg.data.size() != 4248 || msg.width != 1062 || msg.height != 2 ||
            msg.encoding != "16UC1" || msg.is_bigendian) {
            fail("touch_packet", "age_ms=", age * 1000, " bytes=", msg.data.size(),
                 " size=", msg.width, "x", msg.height, " encoding=", msg.encoding,
                 " big_endian=", int(msg.is_bigendian), " expected=4248/1062x2/16UC1/LE");
            return;
        }
        for (size_t i = 0; i < msg.data.size(); i += 2) {
            int raw = msg.data[i] + 256 * msg.data[i + 1];
            if (raw >= raw_limit)
                return fail("touch_limit", "row=", i / 2124, " cell=", i / 2 % 1062,
                            " raw=", raw, " limit=", raw_limit);
        }
        // Повторный пакет не продлевает срок действия скана.
        if (stamp.nanoseconds() <= last_touch_stamp) return;
        last_touch_stamp = stamp.nanoseconds();
        palms_time = Clock::now() - std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(age));
    }

    /**
     * Вход: msg (Bool) — команда блокировки.
     * Выход: void.
     * Описание функции: запрещает новые цели до перезапуска узла.
     */
    void halt(const Flag &msg) {
        if (msg.data) fail("operator_stop");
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
        check_feedback(t);
        if (fault || !last_touch_stamp || t - palms_time >= sample_age) return;
        if (age < 0 || age > 0.12)
            return fail("target_stamp", "age_ms=", age * 1000, " allowed=0..120");
        if (msg.name.size() != count || msg.position.size() != count || msg.effort.size() != count)
            return fail("target_length", "names=", msg.name.size(), " positions=", msg.position.size(),
                        " efforts=", msg.effort.size(), " expected_each=", count);
        if (msg.name != names) {
            auto mismatch = std::mismatch(names.begin(), names.end(), msg.name.begin());
            return fail("joint_order", "expected=", *mismatch.first, " got=", *mismatch.second);
        }
        if (!writers_ok()) return;
        const auto sources = count_publishers("/box/targets");
        if (sources != 1) return fail("target_publishers", "actual=", sources, " expected=1");
        for (int i = 0; i < count; ++i) {
            if (!active) q[i] = state->motor_state[15 + i].q;
            const double value = msg.position[i], effort = msg.effort[i];
            const double limit = active ? tracking : 0.02;
            if (!std::isfinite(value) || !std::isfinite(effort))
                return fail("invalid_target", names[i], " rad=", value, " Nm=", effort);
            if (value < lower[i] || value > upper[i])
                return fail("joint_limit", names[i], " rad=", value, " min=", lower[i], " max=", upper[i]);
            if (std::abs(value - q[i]) > limit)
                return fail("target_step", names[i], " from=", q[i], " to=", value, " limit_rad=", limit);
            if (std::abs(effort) >= torque_cap[i % 7])
                return fail("target_torque", names[i], " Nm=", effort, " limit=", torque_cap[i % 7]);
        }
        if (!active) {
            prepare_waist(t);
            if (fault) return;
        }
        waiting_for_target = false;
        ++accepted;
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
        if (!active || command_conflict) return;
        auto t = Clock::now();
        double dt = std::min(0.002, std::chrono::duration<double>(t - last_tick).count());
        last_tick = t;
        if (!releasing && !fault) {
            check_feedback(t);
            if (t - updated > 250ms)
                fail("target_stale", "age_ms=",
                     std::chrono::duration<double, std::milli>(t - updated).count(), " limit_ms=250");
        }
        if (releasing) weight = std::max(0., weight - dt);
        else if (!fault && !waiting_for_target) weight = std::min(1., weight + dt);

        Command cmd;
        cmd.mode_machine = state->mode_machine;
        cmd.mode_pr = 0;
        hold_waist(cmd);
        cmd.motor_cmd[29].mode = 1;
        cmd.motor_cmd[29].q = weight;
        for (int i = 0; i < count; ++i) {
            if (!fault && !releasing && !waiting_for_target) {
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
        ++published;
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
