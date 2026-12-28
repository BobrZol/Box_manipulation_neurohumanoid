// RH56DFTP v1.0.0, таблица тактильных зон. Смещения указаны в байтах.
rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr tactile_, full_;
rclcpp::TimerBase::SharedPtr polling_;
static constexpr size_t cells = 1062;
using ActualAngles = service_interfaces::srv::Getangleact;
rclcpp::Service<ActualAngles>::SharedPtr angle_service_;

/**
 * Вход: request (Getangleact) — номер кисти, 1 слева, 2 справа.
 * Выход: response.curangle (int16[6]) — углы 0…1000, при ошибке −1.
 * Описание функции: читает ANGLE_ACT одним запросом по существующему соединению.
 */
void read_angles(const ActualAngles::Request::SharedPtr request,
                 ActualAngles::Response::SharedPtr response) {
    response->curangle.fill(-1);
    auto *ctx = get_ctx(request->id);
    std::array<uint16_t, 6> angles{};
    if (!ctx || modbus_read_registers(ctx, 1546, 6, angles.data()) != 6) {
        RCLCPP_WARN(get_logger(), "ANGLE_ACT read failed, hand %d", int(request->id));
        return;
    }
    for (size_t i = 0; i < angles.size(); ++i) {
        response->curangle[i] = static_cast<int16_t>(angles[i]);
    }
}

/**
 * Вход: нет.
 * Выход: void.
 * Описание функции: использует существующие соединения кистей в одной группе ROS.
 */
void start_palms() {
    angle_service_ = create_service<ActualAngles>(
        "/box/hand_angles", std::bind(&HandControl::read_angles, this,
                                     std::placeholders::_1, std::placeholders::_2));
    tactile_ = create_publisher<sensor_msgs::msg::Image>("/box/palms", 1);
    full_ = create_publisher<sensor_msgs::msg::Image>("/box/touch", 1);
    polling_ = create_wall_timer(std::chrono::milliseconds(40),
                                 std::bind(&HandControl::read_palms, this));
}

/**
 * Вход: ctx (modbus_t*) — кисть, dest (uint16_t*) — буфер на 1062 ячейки.
 * Выход: bool — прочитаны все зоны.
 * Описание функции: читает ладонь, затем пальцы от мизинца до большого.
 */
bool read_skin(modbus_t *ctx, uint16_t *dest) {
    if (modbus_read_registers(ctx, 4900, 112, dest) != 112) return false;
    dest += 112;
    for (int finger = 0; finger < 5; ++finger) {
        const int address = 3000 + 370 * finger;
        const int rest = finger == 4 ? 105 : 80;
        // Первые 105 регистров — кончик и ноготь. Максимум Modbus FC03 — 125.
        if (modbus_read_registers(ctx, address, 105, dest) != 105 ||
            modbus_read_registers(ctx, address + 210, rest, dest + 105) != rest)
            return false;
        dest += 105 + rest;
    }
    return true;
}

/**
 * Вход: нет.
 * Выход: void.
 * Описание функции: публикует только целые пары и сохраняет старый канал ладоней.
 */
void read_palms() {
    if (!left_connected_ || !right_connected_) return;
    sensor_msgs::msg::Image msg;
    const auto start = now();
    std::array<uint16_t, 2 * cells> data{};
    // Независимые сокеты. До возврата из callback оба чтения завершены.
    auto left = std::async(std::launch::async, &HandControl::read_skin,
                           this, ctx_left_, data.data());
    const bool right_ok = read_skin(ctx_right_, data.data() + cells);
    const bool left_ok = left.get();
    const double elapsed_ms = (now() - start).seconds() * 1000.;
    if (!left_ok || !right_ok || elapsed_ms < 0) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
            "Tactile scan rejected left_ok=%d right_ok=%d elapsed_ms=%.2f",
            int(left_ok), int(right_ok), elapsed_ms);
        return;
    }
    msg.header.stamp = start;
    msg.header.frame_id = "left_then_right";
    msg.encoding = "16UC1";
    msg.is_bigendian = false;
    msg.height = 2;
    msg.width = cells;
    msg.step = cells * 2;
    msg.data.resize(2 * msg.step);
    for (size_t i = 0; i < data.size(); ++i) {
        msg.data[2*i] = data[i] & 255;
        msg.data[2*i+1] = data[i] >> 8;
    }
    full_->publish(msg);
    msg.height = 16;
    msg.width = 14;
    msg.step = 28;
    msg.data.resize(448);
    for (size_t i = 0; i < 224; ++i) {
        const size_t pos = (8 * (i / 112) + 7 - i % 8) * 28 + 2 * ((i % 112) / 8);
        const uint16_t value = data[(i / 112) * cells + i % 112];
        msg.data[pos] = value & 255;
        msg.data[pos + 1] = value >> 8;
    }
    tactile_->publish(msg);
}
