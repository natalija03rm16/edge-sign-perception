#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "bounded_queue.hpp"

using namespace std::chrono_literals;

TEST(BoundedQueue, KeepsFifoOrder) {
    BoundedQueue<int> q(4);
    for (int i = 0; i < 4; ++i) EXPECT_TRUE(q.push(i));
    for (int i = 0; i < 4; ++i) EXPECT_EQ(q.pop().value(), i);
}

TEST(BoundedQueue, CloseDrainsRemainingItemsThenReturnsNullopt) {
    BoundedQueue<int> q(4);
    q.push(1);
    q.push(2);
    q.close();
    EXPECT_EQ(q.pop().value(), 1);
    EXPECT_EQ(q.pop().value(), 2);
    EXPECT_FALSE(q.pop().has_value());
}

TEST(BoundedQueue, PushAfterCloseIsRejected) {
    BoundedQueue<int> q(4);
    q.close();
    EXPECT_FALSE(q.push(1));
}

TEST(BoundedQueue, PushBlocksWhileFull) {
    BoundedQueue<int> q(1);
    q.push(1);
    std::atomic<bool> pushed{false};
    std::thread producer([&] {
        q.push(2);  // must wait until the consumer makes room
        pushed = true;
    });
    std::this_thread::sleep_for(50ms);
    EXPECT_FALSE(pushed);  // still blocked: the queue is full
    EXPECT_EQ(q.pop().value(), 1);
    producer.join();
    EXPECT_TRUE(pushed);
    EXPECT_EQ(q.pop().value(), 2);
}

TEST(BoundedQueue, CloseWakesBlockedConsumer) {
    BoundedQueue<int> q(1);
    std::atomic<bool> finished{false};
    std::thread consumer([&] {
        EXPECT_FALSE(q.pop().has_value());  // blocks on the empty queue until close()
        finished = true;
    });
    std::this_thread::sleep_for(50ms);
    EXPECT_FALSE(finished);
    q.close();
    consumer.join();
    EXPECT_TRUE(finished);
}

TEST(BoundedQueue, NoItemLostWithManyProducersAndConsumers) {
    BoundedQueue<int> q(8);
    constexpr int kProducers = 4, kPerProducer = 5000;
    std::atomic<long long> sum{0};
    std::atomic<int> count{0};

    std::vector<std::thread> consumers;
    for (int c = 0; c < 3; ++c) {
        consumers.emplace_back([&] {
            while (auto v = q.pop()) {
                sum += *v;
                ++count;
            }
        });
    }
    std::vector<std::thread> producers;
    for (int p = 0; p < kProducers; ++p) {
        producers.emplace_back([&] {
            for (int i = 1; i <= kPerProducer; ++i) q.push(i);
        });
    }
    for (auto& t : producers) t.join();
    q.close();
    for (auto& t : consumers) t.join();

    EXPECT_EQ(count, kProducers * kPerProducer);
    EXPECT_EQ(sum, static_cast<long long>(kProducers) * kPerProducer * (kPerProducer + 1) / 2);
}

TEST(BoundedQueue, ZeroCapacityThrows) {
    EXPECT_THROW(BoundedQueue<int>(0), std::invalid_argument);
}
