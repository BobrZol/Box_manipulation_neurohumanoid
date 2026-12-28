// RH56DFTP v1.0.0, таблица тактильных зон. Смещения указаны в байтах.
rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr tactile_, full_;
rclcpp::TimerBase::SharedPtr polling_;
static constexpr size_t cells = 1062;

/**
 * Вход: нет.
 * Выход: void.
 * Описание функции: использует существующие соединения кистей в одной группе ROS.
 */
void start_palms() {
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
    if (!read_skin(ctx_left_, data.data()) ||
        !read_skin(ctx_right_, data.data() + cells) ||
        (now() - start).seconds() > 0.040) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Incomplete or slow tactile scan");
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
